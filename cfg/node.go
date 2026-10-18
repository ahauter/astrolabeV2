package cfg

import (
	"fmt"
	sitter "github.com/smacker/go-tree-sitter"
)

func(c *Node) Print() {
	fmt.Println("Hello world")	
}

func Parse(
	n *sitter.Node,
	nodes []Node,
	parent_block *Node,
) *Node {
	return nil
}
