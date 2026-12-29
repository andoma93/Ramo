package main

import "github.com/andoma93/Ramo/agent/hardware"

type command struct {
	NodeName             string   `json:"nodeName,omitempty"`
	ClusterName          string   `json:"clusterName,omitempty"`
	ClusterID            string   `json:"clusterID,omitempty"`
	Members              []string `json:"members,omitempty"`
	Risk                 string   `json:"risk,omitempty"`
	openCodeJob          *openCodeJob
	OpenCodeEnabled      *bool  `json:"openCodeEnabled,omitempty"`
	Prompt               string `json:"prompt,omitempty"`
	RemoteUpdatesEnabled *bool  `json:"remoteUpdatesEnabled,omitempty"`
	DiagnosticsEnabled   *bool  `json:"diagnosticsEnabled,omitempty"`

	ImportFolder string   `json:"importFolder,omitempty"` // Local desktop input only.
	CatalogID    string   `json:"catalogID,omitempty"`
	ModelEnabled *bool    `json:"modelEnabled,omitempty"`
	SDKEnabled   *bool    `json:"sdkEnabled,omitempty"`
	SaveSettings bool     `json:"saveSettings,omitempty"`
	Reconnect    bool     `json:"reconnect,omitempty"` // SDK only. Reuse a verified computer pairing.
	ConfigID     int      `json:"configID,omitempty"`
	Remember     bool     `json:"remember,omitempty"` // Local approval only.
	Trust        bool     `json:"trust,omitempty"`    // Local approval only.
	Unlimited    bool     `json:"unlimited,omitempty"`
	Goal         string   `json:"goal,omitempty"`
	Workload     string   `json:"workload"`
	Adaptive     bool     `json:"adaptive"`
	Model        bool     `json:"model"`
	Cpu          bool     `json:"cpu"`
	Gpu          bool     `json:"gpu"`
	Repetitions  int      `json:"repetitions"`
	Op           string   `json:"op"`
	Id           string   `json:"id"`
	Peer         string   `json:"peer"`
	Link         string   `json:"link"`
	Address      string   `json:"address"`
	Port         int      `json:"port"`
	Links        []string `json:"links,omitempty"`
	Browse       bool     `json:"browse"`
	Offer        bool     `json:"offer"`
	Limit        int      `json:"limit"`
	Mib          int      `json:"mib"`
	Seconds      int      `json:"seconds"`
	Fingerprint  string   `json:"fingerprint"`
}
type screen struct {
	Cluster              *clusterView       `json:"cluster,omitempty"`
	Vulkan               string             `json:"vulkan,omitempty"`
	OpenCode             *openCodeView      `json:"openCode,omitempty"`
	Generation           *clusterGeneration `json:"generation,omitempty"`
	RemoteUpdatesEnabled *bool              `json:"remoteUpdatesEnabled,omitempty"`
	RemoteUpdate         *remoteUpdateView  `json:"remoteUpdate,omitempty"`
	DiagnosticsEnabled   *bool              `json:"diagnosticsEnabled,omitempty"`

	ClusterModels     []clusterModel    `json:"clusterModels,omitempty"`
	SDKEnabled        *bool             `json:"sdkEnabled,omitempty"`
	SDKActive         bool              `json:"sdkActive,omitempty"`
	SDKComputer       bool              `json:"sdkComputer,omitempty"`
	SupportsReconnect bool              `json:"supportsReconnect,omitempty"`
	ConfigID          int               `json:"configID,omitempty"`
	AccessError       string            `json:"accessError,omitempty"`
	RetryAccess       bool              `json:"retryAccess,omitempty"`
	CallerPersistent  bool              `json:"callerPersistent,omitempty"`
	Budget            memoryBudget      `json:"budget"`
	Hardware          hardware.Profile  `json:"hardware"`
	Outgoings         []sessionView     `json:"outgoings"`
	Ended             map[string]string `json:"ended"`
	Connecting        bool              `json:"connecting"`
	Alias             string            `json:"alias"`
	Fingerprint       string            `json:"fingerprint"`
	Persistent        bool              `json:"persistent"`
	Browse            bool              `json:"browse"`
	Offer             bool              `json:"offer"`
	Limit             int               `json:"limit"`
	Links             []linkView        `json:"links"`
	Peers             []peerView        `json:"peers"`
	Known             []person          `json:"known"`
	Notice            string            `json:"notice"`
	Incoming          *sessionView      `json:"incoming"`
	Outgoing          *sessionView      `json:"outgoing"`
}
type linkView struct {
	Id      string `json:"id"`
	Title   string `json:"title"`
	Enabled bool   `json:"enabled"`
	Address string `json:"address"`
	Port    int    `json:"port"`
	Auto    bool   `json:"auto,omitempty"`
}
type peerView struct {
	AppVersion      string   `json:"appVersion,omitempty"`
	OS              string   `json:"os,omitempty"`
	OSVersion       string   `json:"osVersion,omitempty"`
	ProtocolVersion string   `json:"protocolVersion,omitempty"`
	Id              string   `json:"id"`
	Name            string   `json:"name"`
	Links           []string `json:"links"`
	Available       bool     `json:"available"`
	Compatible      bool     `json:"compatible"`
}
type person struct {
	Fingerprint string      `json:"fingerprint"`
	Blocked     bool        `json:"blocked"`
	Access      *accessView `json:"access,omitempty"`
}
type sessionView struct {
	ClusterBorrow bool   `json:"clusterBorrow,omitempty"`
	WholeJob      bool   `json:"wholeJob,omitempty"`
	RequestID     string `json:"requestID,omitempty"`
	Reconnect     bool   `json:"reconnect,omitempty"`
	Caller        string `json:"caller,omitempty"`
	// Provider desktop only. Zero means no current measurement.
	WorkerRSSBytes int64 `json:"workerRSSBytes,omitempty"`

	Automatic          bool          `json:"automatic"`
	Trusted            bool          `json:"trusted,omitempty"`
	RequestedUnlimited bool          `json:"requestedUnlimited,omitempty"`
	Unlimited          bool          `json:"unlimited,omitempty"`
	Hardware           *peerHardware `json:"hardware,omitempty"`
	Metrics            []linkMetric  `json:"metrics,omitempty"`
	Workload           string        `json:"workload"`
	Adaptive           bool          `json:"adaptive"`
	Peer               string        `json:"peer"`
	Id                 string        `json:"id"`
	State              string        `json:"state"`
	Fingerprint        string        `json:"fingerprint"`
	Known              bool          `json:"known"`
	Mib                int           `json:"mib"`
	Seconds            int           `json:"seconds"`
	Remaining          int           `json:"remaining"`
	Used               int           `json:"used"`
	Progress           int           `json:"progress"`
	Route              string        `json:"route"`
	Reason             string        `json:"reason"`
	Result             string        `json:"result"`
}
type packet struct {
	Node *clusterAdvert `json:"node,omitempty"`
	// Only a rejected public benchmark can add these to the final close.
	QwenFailure    byte              `json:"qwenFailure,omitempty"`
	QwenMismatchAt wholePosition     `json:"qwenMismatchAt,omitempty"`
	Capacity       *capacitySnapshot `json:"capacity,omitempty"`

	Caller    string        `json:"caller,omitempty"`
	TrustV1   bool          `json:"trustV1,omitempty"`
	Trusted   bool          `json:"trusted,omitempty"`
	Unlimited bool          `json:"unlimited,omitempty"`
	Model     bool          `json:"model,omitempty"`
	Cpu       bool          `json:"cpu,omitempty"`
	Gpu       bool          `json:"gpu,omitempty"`
	Hardware  *peerHardware `json:"hardware,omitempty"`
	Workload  string        `json:"workload"`
	Adaptive  bool          `json:"adaptive"`
	Revision  string        `json:"revision"`
	Op        string        `json:"op"`
	Id        string        `json:"id"`
	Mib       int           `json:"mib"`
	Seconds   int           `json:"seconds"`
	Run       string        `json:"run"`
}
