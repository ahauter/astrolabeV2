// Package syntax exercises Go-specific tree-sitter nodes for the astrolabe analyzer.
package syntax

import (
	"fmt"
	"math"
	"strings"
	"time"
)

// ---------- declarations, consts, generics ----------

type Direction int

const (
	North Direction = iota
	South
	East
	West
)

const (
	_ = iota
	Megabyte
	Gigabyte
)

var (
	globalCounter int
	namedGlobal   = 42
)

type MyInt = int // type_alias
type Coords = [2]float64

// generic function with a union type constraint
func Max[T int | float64 | ~string](a, b T) T {
	if a > b {
		return a
	}
	return b
}

// generic struct with type parameter list
type Stack[T any] struct {
	items []T
}

func (s *Stack[T]) Push(v T) {
	s.items = append(s.items, v)
}

func (s *Stack[T]) Pop() (T, bool) {
	var zero T
	if len(s.items) == 0 {
		return zero, false
	}
	last := s.items[len(s.items)-1]
	s.items = s.items[:len(s.items)-1]
	return last, true
}

// ---------- the shared function set ----------

func fib(n int) int {
	if n <= 1 {
		return n
	}
	return fib(n-1) + fib(n-2)
}

func maxOf(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func sumTo(n int) int {
	total := 0
	for i := 1; i <= n; i++ {
		total += i
	}
	return total
}

func isEven(n int) bool { return n%2 == 0 }

func greet(name string) string {
	return "hello, " + name + "!"
}

func countVowels(s string) int {
	count := 0
	for _, r := range s {
		switch r {
		case 'a', 'e', 'i', 'o', 'u':
			count++
		case 'A', 'E', 'I', 'O', 'U':
			count++
		}
	}
	return count
}

func factorial(n int) int {
	if n == 0 {
		return 1
	}
	return n * factorial(n-1)
}

func dotProduct(xs, ys []float64) float64 {
	sum := 0.0
	for i := 0; i < len(xs); i++ {
		sum += xs[i] * ys[i]
	}
	return sum
}

// variadic parameter declaration + variadic arguments
func join(sep string, parts ...string) string {
	return strings.Join(parts, sep)
}

func variadicCaller() string {
	words := []string{"a", "b", "c"}
	return join("-", words...)
}

// ---------- switch with fallthrough ----------

func grade(score int) string {
	result := ""
	switch {
	case score >= 90:
		result = "A"
		break
	case score >= 80:
		result = "B"
		fallthrough
	case score >= 70:
		result += " (passing)"
		fallthrough
	default:
		result += "?"
	}
	if score < 0 {
		switch score {
		case -1:
			result = "sentinel"
		default:
			result = "negative"
		}
	}
	return result
}

// ---------- defer / named returns / recover ----------

func withDefer(path string) (result string, err error) {
	defer func() {
		if r := recover(); r != nil {
			result = ""
			err = fmt.Errorf("panicked: %v", r)
		}
	}()
	defer fmt.Println("cleanup:", path)
	_ = globalCounter
	return strings.ToUpper(path), nil
}

// ---------- closures / func literals ----------

func makeCounter() func() int {
	count := 0
	return func() int {
		count++
		return count
	}
}

// ---------- goroutines, channels, select ----------

func worker(in <-chan int, out chan<- string) {
	go func() {
		for v := range in {
			out <- fmt.Sprintf("%d", v)
		}
		close(out)
	}()
}

func selectDemo(a, b chan int, stop chan struct{}) int {
	buffered := make(chan int, 4)
	buffered <- 1
	value := <-buffered
	_ = value
	select {
	case v := <-a:
		return v * 2
	case v, ok := <-b:
		if !ok {
			return -1
		}
		return v
	case <-stop:
		return 0
	case buffered <- 2:
		return 2
	case <-time.After(time.Second):
		return -2
	default:
		return 1
	}
}

// ---------- interfaces, type switch, type assertion ----------

type Shape interface {
	Area() float64
	Name() string
}

type Stringish interface {
	String() string
}

type Rect struct {
	Width, Height float64
	tags          [3]string
}

func (r *Rect) Area() float64 { return r.Width * r.Height }
func (r *Rect) Name() string  { return "rect" }

type Circle struct{ Radius float64 }

func (c Circle) Area() float64 { return math.Pi * c.Radius * c.Radius }
func (c Circle) Name() string  { return "circle" }

func describe(s Shape) string {
	var result string
	switch v := s.(type) {
	case Rect:
		result = fmt.Sprintf("rect %vx%v", v.Width, v.Height)
	case *Rect:
		result = "rect pointer"
	case Circle:
		result = fmt.Sprintf("circle r=%v", v.Radius)
	case interface{ Area() float64 }:
		result = fmt.Sprintf("shaped %v", v.Area())
	default:
		result = "unknown"
	}
	if c, ok := s.(Circle); ok {
		result += fmt.Sprintf(" (%v)", c.Radius)
	}
	_ = result
	return result
}

// ---------- labels, goto, inc/dec, blank identifier ----------

func gotoDemo(n int) string {
	x := ""
	if n > 0 {
		goto Late
	}
	x = "early"
	goto End
Late:
	x = "late"
End:
	i := 0
	i++
	i--
	_, remainder := fmt.Sprint(x, i)
	_ = remainder
	return x
}

func labeledBreak(grid [][]int, target int) bool {
	found := false
Scan:
	for row := range grid {
		for col := range grid[row] {
			if grid[row][col] == target {
				found = true
				break Scan
			}
			if grid[row][col] < 0 {
				continue Scan
			}
		}
	}
	return found
}

// ---------- composite literals, conversions, pointers, misc literals ----------

func literalTour() {
	var (
		imaginary = 3 + 4i
		runeLit   = 'π'
		hexLit    = 0xFF
		octLit    = 0o755
		binLit    = 0b1010
		floatLit  = 1.5e-3
		rawStr    = `raw string
with \t not escaped`
		conv   = float64(42)
		ptr    *int
		arr    = [3]int{1, 2, 3}
		infer  = [...]string{"a", "b"}
		slice  = []int{1, 2, 3, 4}
		m      = map[string][]int{"primes": {2, 3, 5}}
		sub    = slice[1:3]
		neg    = slice[len(slice)-1:]
		strukt = struct {
			Shape
			Label string
			Age   int
		}{Shape: Circle{Radius: 2}, Label: "embedded", Age: 3}
	)
	value := 7
	ptr = &value
	*ptr = 8
	_ = strukt
	_ = sub
	_ = neg
	_ = m
	_ = infer
	_ = arr
	_ = conv
	_ = rawStr
	_ = floatLit
	_ = binLit
	_ = octLit
	_ = hexLit
	_ = runeLit
	_ = imaginary
	delete(m, "primes")
	stack := &Stack[MyInt]{}
	stack.Push(1)
	popped, ok := stack.Pop()
	_ = Max(1, 2)
	_ = Max[float64](1.5, 2.5)
	_, _ = popped, ok
}
