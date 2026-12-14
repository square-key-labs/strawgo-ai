package frames

type FlowNodeEnteredFrame struct {
	*SystemFrame
	Node             string
	PreviousNode     string
	Function         string
	NodeMetadata     map[string]any
	FunctionMetadata map[string]any
	Parent           string
}

func NewFlowNodeEnteredFrame(node string) *FlowNodeEnteredFrame {
	return &FlowNodeEnteredFrame{SystemFrame: &SystemFrame{BaseFrame: NewBaseFrame("FlowNodeEnteredFrame")}, Node: node}
}
