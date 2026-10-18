package main

import (
	"context"
	"fmt"
	"os"

	sitter "github.com/smacker/go-tree-sitter"
	"github.com/smacker/go-tree-sitter/golang"
	"github.com/smacker/go-tree-sitter/python"
	cfgP "github.com/ahauter/astrolabev2/cfg"
)

const file_path = "test_file.go"//"./data/thirdRun/gin/c6d07dcc1ee884cf3298855ce05803637010a085/mode.go"
const python_file_path = "./data/pythonRun/langchain/3b06848e15a12a603718fc726a9f35fac45fa2da/langchain/model_laboratory.py"

func getSource(path string) []byte {
	result, err := os.ReadFile(path)
	if err != nil {
		panic("Could not read the file!")
	}
	return result
}

func fullTree(lang string, n *sitter.Node, t map[string]string) {
	if n.IsNamed() {
		if s, exists := t[n.Type()]; exists && s != "" && s != lang {
			t[n.Type()] = "both"
		} else {
			t[n.Type()] = lang
		}
	}
	count := int(n.ChildCount())
	for i := 0; i < count; i++ {
		fullTree(lang, n.Child(i), t)
	}
}

type blockId struct {
	counter int
}
func (b *blockId) newId() int {
	result := b.counter 
	b.counter += 1
	return result
}

func parseCFG(
	n *sitter.Node,
	unknown_nodes *[]string,
	block_ids *blockId,
	parent_block int,
) string {
	result := ""
	if !n.IsNamed() {
		return result
	}
	switch t := n.Type(); t {
	case "comment", "source_file":
	case "function_declaration":
		result += "<ENTRY>"
	case "block":
		id := block_ids.newId()
		result += fmt.Sprintf("<BLOCK Parent: %d Id: %d>", parent_block, id)
		parent_block = id
	default:		
		*unknown_nodes = append(*unknown_nodes, t)
	}

	count := int(n.ChildCount())
	for i := 0; i < count; i ++ {
		result += parseCFG(n.Child(i), unknown_nodes, block_ids, parent_block)
	}
	return result
}

func main() {
	nodes_types := make(map[string]string)
	//fmt.Println("hello world")
	parserPython := sitter.NewParser()
	parserPython.SetLanguage(python.GetLanguage())
	parser := sitter.NewParser()
	parser.SetLanguage(golang.GetLanguage())
	source := getSource(file_path)
	tree, err := parser.ParseCtx(context.Background(), nil, source)
	if err != nil {
		panic("Error parsing tree")
	}

	unknown_nodes := make([]string, 0)
	n := tree.RootNode()

	fullTree("go", n, nodes_types)
	sourcePython := getSource(python_file_path)
	pythonTree, _ := parserPython.ParseCtx(context.Background(), nil, sourcePython)
	fullTree("python", pythonTree.RootNode(), nodes_types)
	for t := range nodes_types {
		fmt.Print(t + ": ")
		fmt.Println(nodes_types[t])
	}

	fmt.Println("====================================================")
	cfg := parseCFG(n, &unknown_nodes, &blockId{counter:0}, 0)
	tmp := cfgP.Parse(n, make([]cfgP.Node, 0), nil)
	counter := 0
	for i, n := range unknown_nodes {
		fmt.Println(n)
		counter = i
	}
	fmt.Println(counter)
	fmt.Println(cfg)
}
