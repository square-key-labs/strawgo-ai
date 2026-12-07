package flows

import (
	"fmt"
	"sort"
	"strings"
)

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func (s Subflow) returns() bool {
	for _, nc := range s.Nodes {
		for _, fc := range nc.Functions {
			if fc.TransitionTo == nil {
				continue
			}
			for _, t := range fc.TransitionTo.targets() {
				if t == Return {
					return true
				}
			}
		}
	}
	return false
}

func (c *FlowConfig) flatten() (*FlowConfig, map[string]string, map[string]string, []Problem) {
	if len(c.Flows) == 0 {
		return c, nil, nil, nil
	}
	var problems []Problem
	problem := func(node, format string, args ...any) {
		problems = append(problems, Problem{Node: node, Message: fmt.Sprintf(format, args...)})
	}
	noDots := func(nodes map[string]NodeConfig) {
		for _, name := range sortedKeys(nodes) {
			if strings.Contains(name, ".") {
				problem(name, "has a '.' in its name, which a config that has subflows cannot have")
			}
		}
	}
	entry := func(name string) string {
		if sub, ok := c.Flows[c.Nodes[name].Flow]; ok && c.Nodes[name].Flow != "" {
			return name + "." + sub.InitialNode
		}
		return name
	}

	noDots(c.Nodes)
	flat := &FlowConfig{InitialNode: entry(c.InitialNode), Nodes: map[string]NodeConfig{}}
	for _, fc := range c.GlobalFunctions {
		flat.GlobalFunctions = append(flat.GlobalFunctions, retarget(fc, entry))
	}
	parents := map[string]string{}
	run := map[string]bool{}
	for _, name := range sortedKeys(c.Nodes) {
		nc := c.Nodes[name]
		if nc.Flow == "" {
			flat.Nodes[name] = retargetNode(nc, entry)
			continue
		}
		if len(nc.TaskMessages) > 0 || nc.RoleMessage != "" || len(nc.Functions) > 0 || len(nc.PreActions) > 0 ||
			len(nc.PostActions) > 0 || nc.ContextStrategy != "" || nc.SummaryPrompt != "" ||
			(nc.RespondImmediately != nil && !*nc.RespondImmediately) {
			problem(name, "a node that runs flow %q takes only flow, return_to and metadata", nc.Flow)
		}
		sub, ok := c.Flows[nc.Flow]
		if !ok {
			problem(name, "runs unknown flow %q", nc.Flow)
			continue
		}
		run[nc.Flow] = true
		if nc.ReturnTo == "" {
			if sub.returns() {
				problem(name, "runs flow %q, which returns, and needs a return_to", nc.Flow)
			}
		} else if _, ok := c.Nodes[nc.ReturnTo]; !ok {
			problem(name, "returns to unknown node %q", nc.ReturnTo)
		}
		inside := func(target string) string {
			if target == Return {
				return entry(nc.ReturnTo)
			}
			return name + "." + target
		}
		for _, inner := range sortedKeys(sub.Nodes) {
			flat.Nodes[name+"."+inner] = retargetNode(sub.Nodes[inner], inside)
			parents[name+"."+inner] = name
		}
	}
	for _, id := range sortedKeys(c.Flows) {
		sub := c.Flows[id]
		if !run[id] {
			problem("", "flow %q is not run by any node", id)
		}
		if len(sub.Nodes) == 0 {
			problem("", "flow %q has no nodes", id)
		}
		if _, ok := sub.Nodes[Return]; ok {
			problem("", "flow %q cannot have a node named %q, which is how its functions leave it", id, Return)
		}
		if _, ok := sub.Nodes[sub.InitialNode]; !ok {
			problem("", "flow %q initial_node %q is not a defined node", id, sub.InitialNode)
		}
		noDots(sub.Nodes)
		for _, inner := range sortedKeys(sub.Nodes) {
			if sub.Nodes[inner].Flow != "" {
				problem(inner, "flow %q node runs a flow, which a subflow's nodes cannot do", id)
			}
		}
	}
	entries := make(map[string]string, len(c.Nodes))
	for name := range c.Nodes {
		entries[name] = entry(name)
	}
	return flat, entries, parents, problems
}

func retargetNode(nc NodeConfig, resolve func(string) string) NodeConfig {
	if len(nc.Functions) == 0 {
		return nc
	}
	fns := make([]FunctionConfig, len(nc.Functions))
	for i, fc := range nc.Functions {
		fns[i] = retarget(fc, resolve)
	}
	nc.Functions = fns
	return nc
}

func retarget(fc FunctionConfig, resolve func(string) string) FunctionConfig {
	t := fc.TransitionTo
	if t == nil {
		return fc
	}
	out := Transition{Field: t.Field}
	if t.Node != "" {
		out.Node = resolve(t.Node)
	}
	if t.Default != "" {
		out.Default = resolve(t.Default)
	}
	if t.Cases != nil {
		out.Cases = make(map[string]string, len(t.Cases))
		for k, v := range t.Cases {
			out.Cases[k] = resolve(v)
		}
	}
	fc.TransitionTo = &out
	return fc
}
