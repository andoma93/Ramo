// Ramo's only local control surface is a pair of pipes inherited from its desktop.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"log"
	"math"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"
)

const MiB = 1 << 20
const reviewTime = 60 * time.Second

type agent struct {
	mu             sync.Mutex
	run            string
	me             *identity
	known          map[string]bool
	links          map[string]*network
	enabled        map[string]bool
	candidates     map[string]*candidate
	listeners      []net.Listener
	networkCancel  context.CancelFunc
	slots          chan struct{}
	browse, offer  bool
	limit          int
	notice, worker string
	in, out        *session
	connecting     context.CancelFunc
	updates        chan struct{}
	lastPrompt     time.Time
}
type session struct {
	sessionView
	ctx       context.Context
	cancel    context.CancelFunc
	deadline  time.Time
	wire      string // Local notification IDs are independent of peer-chosen IDs.
	routes    []route
	send      chan packet
	worker    *worker
	attempts  int
	attached  bool
	accepted  bool
	nextBlock uint64
	data      net.Conn
}

func newAgent(me *identity, path string) *agent {
	a := &agent{me: me, run: randomID(), known: me.peers(), links: inventory(), limit: 1024, networkCancel: func() {},
		worker: path, updates: make(chan struct{}, 1), slots: make(chan struct{}, 16)}
	a.resetLocked("")
	if a.known == nil {
		a.notice = "Cannot read local pairing decisions. Sharing is disabled."
	}
	return a
}
func (a *agent) changed() {
	select {
	case a.updates <- struct{}{}:
	default:
	}
}
func (a *agent) newSession(pin, link string, mib, seconds int) *session {
	ctx, cancel := context.WithCancel(context.Background())
	_, known := a.known[pin]
	return &session{sessionView: sessionView{Id: randomID(), Fingerprint: pin, Known: known, Route: link, Mib: mib, Seconds: seconds},
		ctx: ctx, cancel: cancel, deadline: time.Now().Add(reviewTime), send: make(chan packet, 4)}
}
func (a *agent) live(s *session) bool {
	return s != nil && (s == a.in || s == a.out) && s.ctx.Err() == nil && time.Now().Before(s.deadline)
}
func (a *agent) endLocked(s *session, reason string) {
	if s == nil || (s != a.in && s != a.out) {
		return
	}
	if s == a.in {
		a.in = nil
	} else {
		a.out = nil
	}
	s.cancel()
	a.notice = reason
	a.changed()
}
func (a *agent) end(s *session, reason string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.endLocked(s, reason)
}

func (a *agent) rememberLocked(s *session) {
	if s.Known {
		return
	}
	a.known[s.Fingerprint] = false
	s.Known = true
	if !a.me.save(a.known) {
		a.notice = "Pairing applies to this run only. Saving the device failed."
	}
}
func (a *agent) snapshot() screen {
	a.mu.Lock()
	defer a.mu.Unlock()
	v := screen{Connecting: a.connecting != nil, Alias: alias(a.run), Fingerprint: a.me.fingerprint, Persistent: a.me.path != "", Browse: a.browse, Offer: a.offer, Limit: a.limit,
		Links: []linkView{}, Peers: []peerView{}, Known: []person{}, Notice: a.notice}
	for id, n := range a.links {
		v.Links = append(v.Links, linkView{id, n.title(), a.enabled[id], n.displayAddress(), n.port})
	}
	for k, b := range a.known {
		v.Known = append(v.Known, person{k, b})
	}
	for id, p := range a.candidates {
		if time.Since(p.last) > 33*time.Second {
			delete(a.candidates, id)
			continue
		}
		item := p.peerView
		item.Links = []string{}
		for r, t := range p.routes {
			if time.Now().After(t) {
				delete(p.routes, r)
				continue
			}
			if !slices.Contains(item.Links, r.link) {
				item.Links = append(item.Links, r.link)
			}
		}
		slices.Sort(item.Links)
		item.Available = len(item.Links) > 0
		v.Peers = append(v.Peers, item)
	}
	slices.SortFunc(v.Links, func(x, y linkView) int { return strings.Compare(x.Id, y.Id) })
	slices.SortFunc(v.Peers, func(x, y peerView) int { return strings.Compare(x.Id, y.Id) })
	slices.SortFunc(v.Known, func(x, y person) int { return strings.Compare(x.Fingerprint, y.Fingerprint) })
	view := func(s *session) *sessionView {
		if s == nil {
			return nil
		}
		u := s.sessionView
		u.Remaining = max(0, int(math.Ceil(time.Until(s.deadline).Seconds())))
		return &u
	}
	v.Incoming, v.Outgoing = view(a.in), view(a.out)
	return v
}
func (a *agent) tick() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.refreshLocked()
	for _, s := range []*session{a.in, a.out} {
		if s != nil && !a.live(s) {
			a.endLocked(s, "Time expired. Request again.")
		}
	}
	a.changed()
}

func validTerms(mib, seconds int) bool {
	return mib >= 1 && mib <= 1024 && seconds >= 1 && seconds <= 600
}
func (a *agent) action(c command) {
	a.mu.Lock()
	defer a.mu.Unlock()
	defer a.changed()
	if c.Op == "reset" {
		a.resetLocked("Sharing stopped. Select a trusted link again.")
		return
	}
	if a.known == nil {
		return
	}
	switch c.Op {
	case "configure":
		a.configureLocked(c)
		return
	case "forget", "block":
		if !validID(c.Fingerprint, 64) {
			return
		}
		for _, s := range []*session{a.in, a.out} {
			if s != nil && s.Fingerprint == c.Fingerprint {
				a.endLocked(s, "Device removed. Access ended.")
			}
		}
		if c.Op == "block" {
			a.known[c.Fingerprint] = true
		} else {
			delete(a.known, c.Fingerprint)
		}
		if !a.me.save(a.known) {
			a.notice = "Could not save this decision. It applies to this run only."
		}
		return
	case "request", "manual":
		if a.out != nil || a.connecting != nil {
			a.notice = "Finish the current request first."
			return
		}
		if c.Mib == 0 {
			c.Mib = 256
		}
		if c.Seconds == 0 {
			c.Seconds = 600
		}
		if !validTerms(c.Mib, c.Seconds) {
			a.notice = "Choose 1–1024 MiB and 1–600 seconds."
			return
		}
		routes := a.routesLocked(c)
		if len(routes) == 0 {
			a.notice = "Select an available private address and port on an enabled local link."
			return
		}
		a.startReviewLocked(routes, c.Mib, c.Seconds)
		return
	}
	s := a.out
	if a.in != nil && a.in.Id == c.Id {
		s = a.in
	}
	if s == nil || s.Id != c.Id || !a.live(s) {
		a.notice = "This request is no longer available."
		return
	}
	switch {
	case c.Op == "close":
		a.endLocked(s, "Access ended by the owner.")
	case c.Op == "confirm" && s == a.out && s.State == "verify":
		s.State = "waiting"
		s.deadline = time.Now().Add(reviewTime)
		go a.request(s)
	case c.Op == "allow" && s == a.in && s.State == "pending":
		if !validTerms(c.Mib, c.Seconds) || c.Mib > s.Mib || c.Seconds > s.Seconds || c.Mib > a.limit {
			a.notice = "Choose limits within the request and your local quota."
			return
		}
		s.Mib, s.Seconds = c.Mib, c.Seconds
		s.State = "waiting"
		s.send <- packet{Op: "offer", Mib: s.Mib, Seconds: s.Seconds}
	case c.Op == "accept" && s == a.out && s.State == "offer":
		s.accepted = true
		s.State = "waiting"
		s.send <- packet{Op: "accept", Mib: s.Mib, Seconds: s.Seconds}
	case c.Op == "test" && s == a.out && s.State == "active":
		s.State = "testing"
		s.Result = ""
		s.Progress = 0
		s.nextBlock++
		go a.exercise(s, s.nextBlock)
	}
}

func (a *agent) runDesktop(input io.Reader, output io.Writer) {
	updates := json.NewEncoder(output)
	closed := make(chan struct{})
	go func() {
		defer close(closed)
		scan := bufio.NewScanner(input)
		for scan.Scan() {
			var c command
			if json.Unmarshal(scan.Bytes(), &c) == nil {
				a.action(c)
			}
		}
	}()
	defer a.action(command{Op: "reset"})
	clock := time.NewTicker(time.Second)
	defer clock.Stop()
	a.changed()
	for {
		select {
		case <-closed:
			return
		case <-clock.C:
			a.tick()
		case <-a.updates:
			if updates.Encode(a.snapshot()) != nil {
				return
			}
		}
	}
}
func main() {
	log.SetOutput(io.Discard)
	path, err := os.Executable()
	if err != nil {
		os.Exit(1)
	}
	name := "ramo-worker"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	a := newAgent(device(), filepath.Join(filepath.Dir(path), name))
	a.runDesktop(os.Stdin, os.Stdout)
}
