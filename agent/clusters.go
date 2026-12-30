package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// Membership belongs to the coordinator. A name is a label, never a credential.
type clusterGroup struct {
	ID      string   `json:"id"`
	Name    string   `json:"name"`
	Members []string `json:"members"`
}
type clusterPreferences struct {
	Version  int               `json:"version"`
	Owner    string            `json:"owner"`
	NodeName string            `json:"nodeName"`
	Risk     string            `json:"risk"`
	ActiveID string            `json:"activeID"`
	Groups   []clusterGroup    `json:"groups"`
	Names    map[string]string `json:"names,omitempty"`
}
type clusterState struct {
	clusterPreferences
	Managed bool
	invalid bool
	saved   []byte
	online  map[string]clusterRoute
	next    map[string]time.Time
	probing int
}
type clusterNode struct {
	Fingerprint string `json:"fingerprint"`
	Name        string `json:"name"`
	Peer        string `json:"peer"`
	Online      bool   `json:"online"`
	CapacityMiB int    `json:"capacityMiB"`
	OS          string `json:"os"`
	GPU         bool   `json:"gpu"`
}
type clusterView struct {
	NodeName    string         `json:"nodeName"`
	Risk        string         `json:"risk"`
	ActiveID    string         `json:"activeID"`
	Groups      []clusterGroup `json:"groups"`
	Nodes       []clusterNode  `json:"nodes"`
	Managed     bool           `json:"managed"`
	CapacityMiB int            `json:"capacityMiB"`
}

func validLabel(s string) bool {
	if s == "" || len(s) > 128 || !utf8.ValidString(s) || utf8.RuneCountInString(s) > 32 || strings.TrimSpace(s) != s {
		return false
	}
	for _, r := range s {
		if !unicode.IsPrint(r) || r == utf8.RuneError {
			return false
		}
	}
	return true
}
func (p clusterPreferences) groupIndex(id string) int {
	return slices.IndexFunc(p.Groups, func(g clusterGroup) bool { return g.ID == id })
}
func (p clusterPreferences) valid(owner string) bool {
	if p.Version != 1 || !validID(owner, 64) || p.Owner != owner || !validLabel(p.NodeName) || !validRisk(p.Risk) || p.Groups == nil || len(p.Groups) > 16 || p.ActiveID != "" && p.groupIndex(p.ActiveID) < 0 {
		return false
	}
	if len(p.Names) > 128 {
		return false
	}
	for pin, name := range p.Names {
		if !validID(pin, 64) || pin == owner || !validLabel(name) {
			return false
		}
	}
	for i, g := range p.Groups {
		if !validID(g.ID, 32) || p.groupIndex(g.ID) != i || !validLabel(g.Name) || g.Members == nil || len(g.Members) > 8 {
			return false
		}
		for _, prev := range p.Groups[:i] {
			if strings.EqualFold(prev.Name, g.Name) {
				return false
			}
		}
		for j, pin := range g.Members {
			if !validID(pin, 64) || pin == owner || slices.Contains(g.Members[:j], pin) {
				return false
			}
		}
	}
	return true
}
func loadClusters(me *identity) *clusterState {
	if me == nil || me.path == "" || !validID(me.fingerprint, 64) {
		return nil
	}
	s := &clusterState{clusterPreferences: clusterPreferences{Version: 1, Owner: me.fingerprint, NodeName: "Ramo " + me.fingerprint[:6], Risk: "medium-high", Groups: []clusterGroup{}}, online: map[string]clusterRoute{}, next: map[string]time.Time{}}
	raw, err := readSettings(me.path + ".clusters")
	if errors.Is(err, os.ErrNotExist) {
		return s
	}
	var p clusterPreferences
	if err != nil || strictJSON(raw, &p) != nil || !p.valid(me.fingerprint) {
		s.invalid = true
		return s
	}
	canonical, _ := json.Marshal(p)
	if !bytes.Equal(canonical, raw) {
		s.invalid = true
		return s
	}
	s.saved = raw
	s.clusterPreferences = p
	return s
}
func (a *agent) saveClustersLocked(p clusterPreferences) bool {
	s := a.cluster
	if s == nil || s.invalid || !a.settingsReadyLocked() || !p.valid(a.me.fingerprint) {
		return false
	}
	path := a.me.path + ".clusters"
	guard, err := lockDecisions(path + ".lock")
	if err != nil {
		return false
	}
	defer guard.Close()
	old, e := readSettings(path)
	if e != nil && !errors.Is(e, os.ErrNotExist) || !bytes.Equal(s.saved, old) || e == nil && s.saved == nil {
		return false
	}
	raw, e := json.Marshal(p)
	if e != nil || len(raw) > maxNetworkFile || !replacePrivate(path, raw) {
		return false
	}
	s.saved = raw
	s.clusterPreferences = p
	return true
}
func (a *agent) inClusterLocked(pin string) bool {
	s := a.cluster
	if s == nil {
		return true
	}
	if s.invalid {
		return false
	}
	if s.ActiveID == "" {
		return true
	}
	i := s.groupIndex(s.ActiveID)
	return i >= 0 && slices.Contains(s.Groups[i].Members, pin)
}
func (a *agent) removeMemberLocked(pin string) {
	s := a.cluster
	if s == nil {
		return
	}
	delete(s.online, pin)
	p := s.clusterPreferences
	p.Groups = slices.Clone(p.Groups)
	_, changed := p.Names[pin]
	if changed {
		p.Names = maps.Clone(p.Names)
		delete(p.Names, pin)
	}
	for i, g := range p.Groups {
		if slices.Contains(g.Members, pin) {
			p.Groups[i].Members = slices.DeleteFunc(slices.Clone(g.Members), func(m string) bool { return m == pin })
			changed = true
		}
	}
	if changed && !a.saveClustersLocked(p) {
		s.invalid = true
		a.notice = "Access stopped. Check local cluster settings before using this group again."
	}
}
func (a *agent) clusterActionLocked(c command) {
	s := a.cluster
	if s == nil || s.invalid || !a.settingsReadyLocked() || c.Fingerprint != "" && c.Fingerprint != a.me.fingerprint {
		a.notice = "Cluster settings need a persistent identity and current permissions."
		return
	}
	if c.Op == "borrowCluster" {
		a.borrowClusterLocked(c)
		return
	}
	p := s.clusterPreferences
	p.Groups = slices.Clone(p.Groups)
	i := p.groupIndex(c.ClusterID)
	scope := false
	switch c.Op {
	case "setNodeName":
		if !validLabel(c.NodeName) {
			a.notice = "Choose a name with 1 to 32 printable characters."
			return
		}
		p.NodeName = c.NodeName
	case "setRisk":
		if !validRisk(c.Risk) {
			a.notice = "Select a risk level."
			return
		}
		p.Risk = c.Risk
	case "selectCluster":
		if i < 0 && c.ClusterID != "" {
			a.notice = "Choose an existing cluster."
			return
		}
		p.ActiveID = c.ClusterID
		scope = p.ActiveID != s.ActiveID
	case "deleteCluster":
		if i < 0 {
			a.notice = "This cluster is no longer available."
			return
		}
		p.Groups = slices.Delete(p.Groups, i, i+1)
		if p.ActiveID == c.ClusterID {
			p.ActiveID = ""
			scope = true
		}
	case "saveCluster":
		if !validLabel(c.ClusterName) || len(c.Members) < 1 || len(c.Members) > 8 {
			a.notice = "Name the cluster and select one to eight trusted computers."
			return
		}
		for _, pin := range c.Members {
			if !a.trustsLocked(pin) {
				a.notice = "Verify and trust each member before adding it."
				return
			}
		}
		g := clusterGroup{ID: c.ClusterID, Name: c.ClusterName, Members: slices.Clone(c.Members)}
		if c.ClusterID == "" {
			g.ID = randomID()
			p.Groups = append(p.Groups, g)
		} else if i >= 0 {
			p.Groups[i] = g
		} else {
			a.notice = "This cluster is no longer available."
			return
		}
		p.ActiveID = g.ID
		scope = true
	default:
		return
	}
	if !p.valid(a.me.fingerprint) {
		a.notice = "Use unique names and members. Up to 16 clusters are supported."
		return
	}
	if !a.saveClustersLocked(p) {
		a.notice = "Cluster settings changed or could not be saved. Reopen Ramo."
		return
	}
	if c.Op == "setRisk" {
		a.purgeIdleLocked()
	}
	if scope {
		a.cancelGenerationLocked()
		for _, session := range slices.Clone(a.out) {
			if session.clusterBorrow && !a.inClusterLocked(session.Fingerprint) {
				a.endLocked(session, "Cluster changed.")
			}
		}
	}
	a.applyRiskLocked()
	a.notice = ""
}
func (a *agent) clusterViewLocked() *clusterView {
	s := a.cluster
	if s == nil || a.caller != "desktop" {
		return nil
	}
	v := &clusterView{NodeName: s.NodeName, Risk: s.Risk, Managed: s.Managed, ActiveID: s.ActiveID, Groups: slices.Clone(s.Groups), Nodes: []clusterNode{}, CapacityMiB: a.riskLimitLocked()}
	if a.in != nil || !a.offer || s.invalid {
		v.CapacityMiB = 0
	}
	if s.invalid || !a.settingsReadyLocked() {
		return v
	}
	for pin, rule := range a.me.access {
		if rule != trustedRule() || a.deniedLocked(pin) {
			continue
		}
		if blocked, ok := a.known[pin]; !ok || blocked {
			continue
		}
		n := clusterNode{Fingerprint: pin, Name: fmt.Sprintf("Ramo %s", pin[:6])}
		if name := s.Names[pin]; name != "" {
			n.Name = name
		}
		if r, ok := s.online[pin]; ok {
			n.Name, n.OS = r.Name, r.OS
			if a.validRouteLocked(r) {
				n.Online, n.Peer, n.CapacityMiB, n.GPU = true, r.peer, r.MiB, r.GPU
			}
		}
		v.Nodes = append(v.Nodes, n)
	}
	slices.SortFunc(v.Nodes, func(x, y clusterNode) int {
		if x.Name == y.Name {
			return strings.Compare(x.Fingerprint, y.Fingerprint)
		}
		return strings.Compare(x.Name, y.Name)
	})
	return v
}

// Cache only a label authenticated against a currently trusted key. Offline
// names are UI hints. A live TLS status is always required to route a job.
func (a *agent) rememberNameLocked(pin, name string) {
	p := a.cluster.clusterPreferences
	if p.Names[pin] == name || !a.trustsLocked(pin) || !validLabel(name) {
		return
	}
	p.Names = maps.Clone(p.Names)
	if p.Names == nil {
		p.Names = map[string]string{}
	}
	p.Names[pin] = name
	a.saveClustersLocked(p)
}
