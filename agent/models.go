package main

type command struct {
	Op          string   `json:"op"`
	Id          string   `json:"id"`
	Peer        string   `json:"peer"`
	Link        string   `json:"link"`
	Address     string   `json:"address"`
	Port        int      `json:"port"`
	Links       []string `json:"links"`
	Browse      bool     `json:"browse"`
	Offer       bool     `json:"offer"`
	Limit       int      `json:"limit"`
	Mib         int      `json:"mib"`
	Seconds     int      `json:"seconds"`
	Fingerprint string   `json:"fingerprint"`
}
type screen struct {
	Connecting  bool         `json:"connecting"`
	Alias       string       `json:"alias"`
	Fingerprint string       `json:"fingerprint"`
	Persistent  bool         `json:"persistent"`
	Browse      bool         `json:"browse"`
	Offer       bool         `json:"offer"`
	Limit       int          `json:"limit"`
	Links       []linkView   `json:"links"`
	Peers       []peerView   `json:"peers"`
	Known       []person     `json:"known"`
	Notice      string       `json:"notice"`
	Incoming    *sessionView `json:"incoming"`
	Outgoing    *sessionView `json:"outgoing"`
}
type linkView struct {
	Id      string `json:"id"`
	Title   string `json:"title"`
	Enabled bool   `json:"enabled"`
	Address string `json:"address"`
	Port    int    `json:"port"`
}
type peerView struct {
	Id         string   `json:"id"`
	Name       string   `json:"name"`
	Links      []string `json:"links"`
	Available  bool     `json:"available"`
	Compatible bool     `json:"compatible"`
}
type person struct {
	Fingerprint string `json:"fingerprint"`
	Blocked     bool   `json:"blocked"`
}
type sessionView struct {
	Id          string `json:"id"`
	State       string `json:"state"`
	Fingerprint string `json:"fingerprint"`
	Known       bool   `json:"known"`
	Mib         int    `json:"mib"`
	Seconds     int    `json:"seconds"`
	Remaining   int    `json:"remaining"`
	Used        int    `json:"used"`
	Progress    int    `json:"progress"`
	Route       string `json:"route"`
	Reason      string `json:"reason"`
	Result      string `json:"result"`
}
type packet struct {
	Op      string `json:"op"`
	Id      string `json:"id"`
	Mib     int    `json:"mib"`
	Seconds int    `json:"seconds"`
	Run     string `json:"run"`
}
