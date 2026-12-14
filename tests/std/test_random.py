"""std.random: its errors. The tests that it gives the same numbers as NumPy's default generator are cases in
tests/cases/std/random.nlt, holding NumPy's numbers (decision 0026)."""


def test_errors():
    from support import panic_line, run

    for body, msg in [
        ("var g = random.Generator.seeded([3, -1])\n print(g.random())", "random: seeds must not be negative, got -1"),
        ("var g = random.Generator.new(1)\n print(g.integers(5, 5))", "random: integers needs lo < hi, got 5 and 5"),
    ]:
        out, err, code = run(f"import std.random\nfn main() {{\n {body}\n}}\n")
        assert code == 101, err
        assert panic_line(err).endswith(msg), err
