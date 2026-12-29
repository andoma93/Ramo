package main

import (
	"context"
	"net"
	"net/netip"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"time"

	mdns "github.com/libp2p/zeroconf/v2"
)

const serviceType = "_ramo._tcp"

type network struct {
	ctx       context.Context
	cancel    context.CancelFunc
	listeners []net.Listener
	listening string
	iface     net.Interface
	prefixes  []netip.Prefix
	port      int
	auto      bool
}
type route struct {
	// Each selection has its own lifetime, even when the OS reuses an interface name.
	scope  context.Context
	link   string
	index  int
	source netip.Addr
	target netip.AddrPort
	run    string
}
type candidate struct {
	peerView
	routes map[route]time.Time
	last   time.Time
}

func alias(run string) string { return "Ramo " + run[:6] }
func local(ip netip.Addr) bool {
	return (ip.IsLinkLocalUnicast() || ip.IsPrivate()) && !ip.Is4In6()
}

// Automatic browsing is narrower than manual selection. An interface with a
// public IPv4 address or only a global IPv6 network plus link-local addresses
// must not look like a direct cable simply because it also has an fe80 address.
func automaticLAN(n net.Interface, addresses []netip.Prefix) bool {
	const required = net.FlagUp | net.FlagRunning | net.FlagBroadcast | net.FlagMulticast
	if n.Index <= 0 || len(n.HardwareAddr) != 6 || n.Flags&required != required ||
		n.Flags&(net.FlagLoopback|net.FlagPointToPoint) != 0 {
		return false
	}
	var private, direct, public6 bool
	for _, p := range addresses {
		ip := p.Addr()
		if !p.IsValid() || p.Bits() == 0 || ip.Is4In6() {
			return false
		}
		switch {
		case ip.IsPrivate():
			private = true
		case ip.IsLinkLocalUnicast():
			direct = true
		case ip.IsGlobalUnicast() && ip.Is4():
			return false
		case ip.IsGlobalUnicast():
			public6 = true
		}
	}
	return private || direct && !public6
}

func inventory() map[string]*network {
	all, _ := net.Interfaces()
	links := make(map[string]*network)
	for _, n := range all {
		if n.Flags&(net.FlagLoopback|net.FlagPointToPoint|net.FlagUp) != net.FlagUp || n.Index <= 0 {
			continue
		}
		if runtime.GOOS == "darwin" && !strings.HasPrefix(n.Name, "en") && !strings.HasPrefix(n.Name, "bridge") {
			continue
		}
		addrs, _ := n.Addrs()
		l := &network{iface: n}
		var addresses []netip.Prefix
		for _, v := range addrs {
			p, e := netip.ParsePrefix(v.String())
			if e == nil {
				addresses = append(addresses, p)
				if p.Bits() > 0 && local(p.Addr()) {
					l.prefixes = append(l.prefixes, p)
				}
			}
		}
		l.auto = len(addresses) == len(addrs) && automaticLAN(n, addresses) && lanAdapter(n)
		if len(l.prefixes) == 0 {
			continue
		}
		slices.SortFunc(l.prefixes, func(x, y netip.Prefix) int { return x.Addr().Compare(y.Addr()) })
		links[n.Name] = l
	}
	return links
}

func scoped(ip netip.Addr, link string) netip.Addr {
	if ip.Is6() && ip.IsLinkLocalUnicast() {
		return ip.WithZone(link)
	}
	return ip
}
func (n *network) find(ip netip.Addr, port int, run string) (route, bool) {
	if !local(ip) || port <= 0 || port > 65535 || (ip.Zone() != "" && (!ip.IsLinkLocalUnicast() || ip.Zone() != n.iface.Name)) {
		return route{}, false
	}
	ip = ip.WithZone("")
	for _, p := range n.prefixes {
		if p.Contains(ip) {
			if ip.Is4() && p.Bits() <= 30 {
				v := ip.As4()
				mask := uint32(0xffffffff) >> p.Bits()
				host := (uint32(v[0])<<24 | uint32(v[1])<<16 | uint32(v[2])<<8 | uint32(v[3])) & mask
				if host == mask || host == 0 {
					return route{}, false
				}
			}
			id := n.iface.Name
			return route{n.ctx, id, n.iface.Index, scoped(p.Addr(), id), netip.AddrPortFrom(scoped(ip, id), uint16(port)), run}, true
		}
	}
	return route{}, false
}
func (r route) dial(ctx context.Context) (net.Conn, error) {
	d := net.Dialer{Timeout: 3 * time.Second, LocalAddr: net.TCPAddrFromAddrPort(netip.AddrPortFrom(r.source, 0))}
	if r.index > 0 {
		d.Control = func(_, _ string, raw syscall.RawConn) error {
			var err error
			if e := raw.Control(func(fd uintptr) { err = bindLink(fd, r.index, r.source.Is6()) }); e != nil {
				return e
			}
			return err
		}
	}
	return d.DialContext(ctx, "tcp", r.target.String())
}

func (n *network) stop() {
	if n.cancel != nil {
		n.cancel()
		n.ctx, n.cancel = nil, nil
	}
	for _, listener := range n.listeners {
		listener.Close()
	}
	n.listeners = nil
	n.port, n.listening = 0, ""
}

func (a *agent) refreshLocked() {
	a.reconcileLocked(inventory())
}

func (a *agent) reconcileLocked(next map[string]*network) {
	for id := range a.enabled {
		old, n := a.links[id], next[id]
		// A public address can appear while local prefixes stay unchanged.
		// Revoke the active selection if the LAN loses its eligibility.
		if old != nil && n != nil && (!old.auto || n.auto) && old.iface.Index == n.iface.Index &&
			slices.Equal(old.iface.HardwareAddr, n.iface.HardwareAddr) && slices.Equal(old.prefixes, n.prefixes) {
			old.auto = n.auto
			next[id] = old
			continue
		}
		if old != nil {
			old.stop()
		}
		delete(a.enabled, id)
		// Until route selection finishes, retire the pending request on
		// any change. Never migrate an active KV session to a new route.
		g := a.generation
		if a.team.busy() || len(a.enabled) == 0 || g == nil || !g.local && (g.controlLink == "" || g.dataLink == "" ||
			g.controlLink == id || g.dataLink == id) {
			a.cancelGenerationLocked()
		}
		if a.connecting != nil {
			a.connecting()
			a.connecting = nil
		}
		for _, peer := range a.candidates {
			for r := range peer.routes {
				if r.link == id {
					delete(peer.routes, r)
				}
			}
		}
		reason := "Network changed. " + id + " was deselected."
		for _, s := range append([]*session{a.in}, a.out...) {
			if s != nil && (s.controlLink == id || s.Route == id) {
				a.endLocked(s, reason)
			}
		}
		a.notice = reason
		if len(a.enabled) == 0 {
			a.browse, a.offer = false, false
			a.candidates = make(map[string]*candidate)
		}
	}
	a.links = next
}

func (a *agent) resetLocked(reason string) {
	a.cancelGenerationLocked()
	a.stopOpenCodeLocked()
	a.remoteUpdate = nil
	a.closeSDKLocked()
	if a.connecting != nil {
		a.connecting()
		a.connecting = nil
	}
	for _, l := range a.links {
		l.stop()
	}
	a.enabled = make(map[string]bool)
	a.browse = false
	a.offer = false
	a.candidates = make(map[string]*candidate)
	a.endLocked(a.in, reason)
	for len(a.out) > 0 {
		a.endLocked(a.out[len(a.out)-1], reason)
	}
	a.notice = reason
}

func (a *agent) configureLocked(c command) {
	a.resetLocked("Network settings changed. Previous sessions ended.")
	if c.Limit < 1 || c.Limit > maxGrantMiB {
		return
	}
	a.limit = c.Limit
	for _, id := range c.Links {
		if a.links[id] != nil && a.sdkLinkAllowed(id, a.links[id]) {
			a.enabled[id] = true
		}
	}
	if len(a.enabled) == 0 {
		return
	}
	a.browse, a.offer, a.notice = c.Browse, c.Offer, ""
	for id := range a.enabled {
		ctx, cancel := context.WithCancel(context.Background())
		a.links[id].ctx, a.links[id].cancel = ctx, cancel
		n := *a.links[id]
		if a.browse {
			for _, v := range []mdns.IPType{mdns.IPv4, mdns.IPv6} {
				if slices.ContainsFunc(n.prefixes, func(p netip.Prefix) bool { return p.Addr().Is4() == (v == mdns.IPv4) }) {
					go a.browseOn(ctx, n, v)
				}
			}
		}
		if !a.offer {
			continue
		}
		var ips []string
		for _, p := range n.prefixes {
			ip := scoped(p.Addr(), id)
			addr := net.TCPAddrFromAddrPort(netip.AddrPortFrom(ip, uint16(n.port)))
			l, e := net.ListenTCP("tcp", addr)
			if e != nil {
				continue
			}
			n.port = l.Addr().(*net.TCPAddr).Port
			ips = append(ips, p.Addr().String())
			a.links[id].listeners = append(a.links[id].listeners, l)
			go a.listen(ctx, l, n)
		}
		a.links[id].port = n.port
		if len(ips) > 0 {
			a.links[id].listening = ips[0]
		}
		if len(ips) == 0 {
			a.notice = "No listener on " + id + ". Check local network permission."
			continue
		}
		go a.announce(ctx, n, ips)
	}
}
func (a *agent) discoveryError(ctx context.Context) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if ctx.Err() == nil {
		a.notice = "Multicast unavailable. Check network permissions or enter the address manually."
		a.changed()
	}
}
func (a *agent) announce(ctx context.Context, n network, ips []string) {
	srv, e := mdns.RegisterProxy(alias(a.run), serviceType, "local", n.port, "ramo-"+strings.ToLower(a.run), ips, discoveryText(a.run), []net.Interface{n.iface}, mdns.TTL(12))
	if e != nil {
		a.discoveryError(ctx)
		return
	}
	<-ctx.Done()
	srv.Shutdown()
}
func (a *agent) browseOn(ctx context.Context, n network, family mdns.IPType) {
	// Renew the bounded browse window even when a library coalesces repeated replies.
	for ctx.Err() == nil {
		trial, stop := context.WithTimeout(ctx, 6*time.Second)
		entries := make(chan *mdns.ServiceEntry, 32)
		done := make(chan error, 1)
		go func() {
			done <- mdns.Browse(trial, serviceType, "local", entries, mdns.SelectIPTraffic(family), mdns.SelectIfaces([]net.Interface{n.iface}))
		}()
	read:
		for {
			select {
			case v, ok := <-entries:
				if !ok {
					entries = nil
					continue
				}
				a.mu.Lock()
				if ctx.Err() == nil {
					a.recordLocked(n, v)
				}
				a.mu.Unlock()
			case err := <-done:
				if err != nil && trial.Err() == nil {
					stop()
					a.discoveryError(ctx)
					return
				}
				break read
			}
		}
		stop()
	}
}

func (a *agent) recordLocked(n network, v *mdns.ServiceEntry) {
	peer, ok := discoveryPeer(v.Text)
	if !ok || peer.Id == a.run {
		return
	}
	run := peer.Id
	for _, ip := range append(slices.Clone(v.AddrIPv4), v.AddrIPv6...) {
		address, err := netip.ParseAddr(ip.String())
		if err != nil {
			continue
		}
		r, ok := n.find(address, v.Port, run)
		if !ok {
			continue
		}
		p := a.candidates[run]
		if p == nil {
			if len(a.candidates) >= 64 {
				return
			}
			p = &candidate{routes: make(map[route]time.Time)}
			a.candidates[run] = p
		} else if p.ProtocolVersion != peer.ProtocolVersion {
			// A run should only speak one revision. Never promote routes
			// learned from an incompatible announcement to eligible routes.
			clear(p.routes)
		}
		if _, ok := p.routes[r]; !ok && len(p.routes) >= 16 {
			continue
		}
		p.peerView = peer
		p.last = time.Now()
		p.routes[r] = p.last.Add(13 * time.Second)
		a.changed()
	}
}
func (a *agent) routesLocked(c command) []route {
	if c.Op == "manual" {
		n := a.links[c.Link]
		ip, e := netip.ParseAddr(c.Address)
		if !a.enabled[c.Link] || n == nil || e != nil {
			return nil
		}
		r, ok := n.find(ip, c.Port, "")
		if !ok {
			return nil
		}
		for _, v := range a.links {
			for _, p := range v.prefixes {
				if p.Addr() == ip.WithZone("") {
					return nil
				}
			}
		}
		return []route{r}
	}
	p := a.candidates[c.Peer]
	if !a.browse || p == nil || !p.Compatible {
		return nil
	}
	var list []route
	for r, expires := range p.routes {
		if time.Now().Before(expires) && a.enabled[r.link] && (c.Link == "" || r.link == c.Link) {
			list = append(list, r)
		}
	}
	slices.SortFunc(list, func(x, y route) int { return x.target.Compare(y.target) })
	return list
}

func (a *agent) listen(ctx context.Context, l net.Listener, n network) {
	for {
		c, e := l.Accept()
		if e != nil {
			return
		}
		addr := c.RemoteAddr().(*net.TCPAddr).AddrPort()
		if _, ok := n.find(addr.Addr(), int(addr.Port()), ""); !ok {
			c.Close()
			continue
		}
		select {
		case a.slots <- struct{}{}:
			go func() { defer func() { <-a.slots }(); a.serve(ctx, c, n.iface.Name) }()
		default:
			c.Close()
		}
	}
}

func (n *network) displayAddress() string {
	if n.listening != "" {
		return n.listening
	}
	return n.prefixes[0].Addr().String()
}
func (n *network) title() string {
	if runtime.GOOS == "linux" && strings.HasPrefix(n.iface.Name, "wl") {
		return "Wi-Fi · " + n.iface.Name
	}
	if strings.HasPrefix(n.iface.Name, "bridge") {
		return "Wired bridge · " + n.iface.Name
	}
	return n.iface.Name
}
