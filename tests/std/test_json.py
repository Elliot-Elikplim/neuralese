"""std.json: parsing, writing, accessors, equality and the errors a bad document gets. Every program also runs under
the sanitizers, so these are memory-safety tests for the reader and writer as well."""

from support import ok


def test_reader_numbers_and_repeated_keys():
    # Numbers take a fast path (ints, and floats whose digits and power of ten are exact doubles) or strtod; both
    # must give the same value Python does. Keys go through a cache of recent keys; colliding, long and escaped
    # keys must still come back right.
    nums = [
        "0",
        "-0",
        "7",
        "-12",
        "9223372036854775807",
        "-9223372036854775808",
        "9223372036854775808",
        "-9223372036854775809",
        "12345678901234567890123",
        "0.1",
        "-0.5",
        "4.35",
        "1e22",
        "1e23",
        "123.456e-7",
        "9007199254740993",
        "9007199254740993.0",
        "2.2250738585072014e-308",
        "1.7976931348623157e308",
        "1e-400",
        "0.000000000000000000000000000001",
        "123456789.123456789",
        "5e-324",
        "1E+2",
        "3.0e0",
    ]
    parts = []
    for n in nums:
        v = float(n) if any(c in n for c in ".eE") or not -(2**63) <= int(n) < 2**63 else int(n)
        parts.append(("I " if isinstance(v, int) else "F ") + (str(v) if isinstance(v, int) else repr(v)))
    src = """import std.json
fn main() {
    let v = json.parse("[NUMS]").unwrap()
    for x in v.as_list().unwrap() {
        match x {
            Int(i) => print("I " + str(i))
            Float(f) => print("F " + str(f))
            _ => print("?")
        }
    }
    var text = "["
    for r in 0..3 {
        if r > 0 { text += "," }
        text += "{"
        for i in 0..600 {
            if i > 0 { text += "," }
            text += "\\"k" + str((i * 7 + r) % 600) + "\\":" + str(i)
        }
        text += ",\\"a key that is longer than thirty-two bytes\\":1,\\"tab\\\\tkey\\":2}"
    }
    text += "]"
    let docs = json.parse(text).unwrap()
    var sum = 0
    for r in 0..3 {
        let d = docs.at(r).unwrap()
        for i in 0..600 { sum += d.get("k" + str(i)).unwrap().as_int().unwrap() }
        sum += d.get("a key that is longer than thirty-two bytes").unwrap().as_int().unwrap()
        sum += d.get("tab\\tkey").unwrap().as_int().unwrap()
        print(d.len())
    }
    print(sum)
}
""".replace("NUMS", ",".join(nums))
    ok(src, "\n".join(parts) + "\n602\n602\n602\n" + str(3 * (sum(range(600)) + 3)) + "\n")
