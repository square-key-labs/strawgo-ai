package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

func fakeServer(t *testing.T, tools map[*sdk.Tool]string) *Client {
	t.Helper()
	srv := sdk.NewServer(&sdk.Implementation{Name: "fake", Version: "1"}, nil)
	for tool, text := range tools {
		srv.AddTool(tool, func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: text}}}, nil
		})
	}
	hs := httptest.NewServer(sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil))
	t.Cleanup(hs.Close)
	return newClient(t, hs.URL)
}

func newClient(t *testing.T, url string, opts ...Option) *Client {
	t.Helper()
	c, err := New(StreamableHTTPParams{URL: url}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c
}

func rawSchema(t *testing.T, s string) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(s), &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestToolSchemaDefsAreInlined(t *testing.T) {
	schema := rawSchema(t, `{
		"type": "object",
		"properties": {
			"color": {"$ref": "#/$defs/Color", "description": "pick one"},
			"tree": {"$ref": "#/$defs/Node"}
		},
		"required": ["color"],
		"$defs": {
			"Color": {"type": "string", "enum": ["red", "blue"]},
			"Node": {"type": "object", "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}}}
		}
	}`)
	c := fakeServer(t, map[*sdk.Tool]string{{Name: "paint", Description: "paints", InputSchema: schema}: "ok"})
	tools, err := c.Tools(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(tools.Functions) != 1 {
		t.Fatalf("tools = %+v", tools.Functions)
	}
	got := tools.Functions[0].Properties
	want := rawSchema(t, `{
		"color": {"type": "string", "enum": ["red", "blue"], "description": "pick one"},
		"tree": {"type": "object", "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {}}}}
	}`)
	if !reflect.DeepEqual(got, want) {
		g, _ := json.Marshal(got)
		t.Fatalf("properties = %s", g)
	}
	if !reflect.DeepEqual(tools.Functions[0].Required, []string{"color"}) {
		t.Fatalf("required = %v", tools.Functions[0].Required)
	}
}

func TestOutputFilterResultDeliveredAsIs(t *testing.T) {
	tool := &sdk.Tool{Name: "lookup", InputSchema: map[string]any{"type": "object"}}
	for name, tc := range map[string]struct {
		filter OutputFilter
		want   any
	}{
		"empty string": {func(any) (any, error) { return "", nil }, ""},
		"non-string":   {func(any) (any, error) { return map[string]any{"n": 1}, nil }, map[string]any{"n": 1}},
		"nil":          {func(any) (any, error) { return nil, nil }, nil},
		"failing":      {func(any) (any, error) { return nil, errors.New("boom") }, fallbackResult},
	} {
		t.Run(name, func(t *testing.T) {
			c := fakeServer(t, map[*sdk.Tool]string{tool: "raw"})
			c.outputFilters["lookup"] = tc.filter
			if err := c.Start(context.Background()); err != nil {
				t.Fatal(err)
			}
			got, err := c.CallTool(context.Background(), "lookup", nil)
			if err != nil || !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("got %#v, %v; want %#v", got, err, tc.want)
			}
		})
	}
}
