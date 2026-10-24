// Exercise JavaScript-specific tree-sitter nodes for the astrolabe analyzer.
import defaultExport from "./mod.js";
import { a as b, c } from "./other.js";
import * as ns from "./ns.js";

export const VERSION = "0.1.0";
export function greet(name) {
  return `hello, ${name}!`; // template literal with interpolation
}
export { b as renamed, c };

// ---------- classes ----------

class Animal {
  #sound; // private field
  static count = 0;

  static {
    Animal.count = 0; // static initialization block
  }

  constructor(name, sound) {
    this.name = name;
    this.#sound = sound;
    Animal.count++;
  }

  get speaks() {
    return this.#sound;
  }

  set speaks(value) {
    this.#sound = value;
  }

  #privateMethod() {
    return `${this.name} hides a secret`;
  }

  describe() {
    return `${this.name} says ${this.speaks}; ${this.#privateMethod()}`;
  }
}

class Dog extends Animal {
  constructor(name) {
    super(name, "woof"); // super call
  }

  static from(json) {
    return new Dog(json.name);
  }

  fetch(toy = "ball", ...extras) {
    return `${toy}/${extras.length}`;
  }
}

// ---------- shared functions ----------

function fib(n) {
  return n <= 1 ? n : fib(n - 1) + fib(n - 2);
}

function maxOf(a, b) {
  return a > b ? a : b;
}

function sumTo(n) {
  let total = 0;
  for (let i = 1; i <= n; i++) total += i;
  return total;
}

const isEven = (n) => n % 2 === 0;

function countVowels(s) {
  let count = 0;
  const vowels = new Set(["a", "e", "i", "o", "u"]);
  for (const ch of s.toLowerCase()) {
    if (vowels.has(ch)) count++;
  }
  return count;
}

function factorial(n) {
  let result = 1;
  do {
    result *= n;
    n--;
  } while (n > 1);
  return result;
}

function dotProduct(xs, ys) {
  let sum = 0;
  for (let i in xs) {
    if (Object.prototype.hasOwnProperty.call(xs, i)) {
      sum += xs[i] * ys[i];
    }
  }
  return sum;
}

// ---------- switch with fallthrough ----------

function grade(score) {
  let letter = "";
  switch (true) {
    case score >= 90:
      letter = "A";
      break;
    case score >= 80:
      letter = "B";
    // fallthrough intended
    case score >= 70:
      letter = "C";
      break;
    default:
      letter = "F";
  }
  return letter;
}

// ---------- labeled statements ----------

function findInMatrix(rows, target) {
  let found = false;
  outer: for (const row of rows) {
    for (const cell of row) {
      if (cell === target) {
        found = true;
        break outer;
      }
      if (cell === -1) continue outer;
    }
  }
  return found;
}

// ---------- destructuring, spread, rest ----------

function destructureDemo() {
  const [first, , third = 30, ...rest] = [1, 2];
  const { name: who, age = 40, ...others } = { name: "ada", tags: ["x"] };
  const { nested: { deep } } = { nested: { deep: 1 } };
  const merged = [...rest, ...(others.tags ?? [])];
  const copy = { ...others, extra: 1 };
  return [first, third, merged, copy, deep, who, age];
}

// ---------- optional chaining, nullish, logical assignment ----------

function modernOperators(user) {
  const city = user?.address?.city ?? "unknown";
  const fn = user?.["callback"]?.();
  let a = null;
  a ||= 1;
  a &&= 2;
  a ??= 3;
  const power = 2 ** 10;
  const inSet = "x" in new Map();
  const typeofWin = typeof window === "undefined" ? null : window;
  const voided = void 0;
  const obj = { key: 1 };
  delete obj.key;
  return [city, fn, a, power, inSet, typeofWin, voided, obj];
}

// ---------- generators ----------

function* counter(limit) {
  for (let i = 0; i < limit; i++) {
    yield i;
  }
}

function* chain(...generators) {
  for (const gen of generators) {
    yield* gen;
  }
}

// ---------- async ----------

async function* streamItems(items) {
  for (const item of items) {
    await Promise.resolve(item);
    yield item;
  }
}

async function fetchAll(urls) {
  const out = [];
  for await (const u of streamItems(urls)) {
    out.push(await Promise.resolve(u));
  }
  return out;
}

// ---------- tagged templates, regex, BigInt, misc literals ----------

function highlight(strings, ...values) {
  return strings.reduce(
    (acc, part, i) => acc + part + (i < values.length ? String(values[i]).toUpperCase() : ""),
    ""
  );
}

const styled = highlight`select ${["a", "b"]} from ${"users"}`;

const EMAIL = /^(\w+)@([\w.]+)$/gims;
const big = 12345678901234567890n;
const binary = 0b1111;
const octal = 0o755;
const hex = 0xff;
const un = (-big / 2n) % 3n;
const rounded = Math.round(un) ** 2;

// ---------- IIFE, closures, try/catch/finally ----------

const identity = (function (x) {
  return x;
})(7);

const double = ((x) => x * 2)(8);

function makeAdder(base) {
  return function (x) {
    return base + x; // closure over parameter
  };
}

function risky(n) {
  const map = new Map([[1, "one"]]);
  try {
    if (n < 0) throw new RangeError("negative");
    return map.get(n) ?? JSON.parse("{}");
  } catch {
    // parameterless catch
    return "no-param catch";
  } finally {
    console.warn("done");
  }
}

// ---------- dynamic import, symbols, prototypes ----------

const symbolTag = Symbol("tag");
const symbolDesc = Symbol.for("shared");

async function lazyModule() {
  const mod = await import("./mod.js");
  return typeof mod === "object" ? mod.default : null;
}

export default class Analyzer {
  analyze(source) {
    return source.split(/\n/);
  }
}

void defaultExport;
void ns;
void ns;
