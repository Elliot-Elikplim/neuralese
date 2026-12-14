class Person:
    __slots__ = ("name", "age", "tags")

    def __init__(self, name, age, tags):
        self.name, self.age, self.tags = name, age, tags


people = [Person("person" + str(i), i % 90, ["t" + str(i % 7)]) for i in range(300000)]
total = hits = 0
for p in people:
    if p.name.endswith("7") and p.tags[0] != "t3":
        total += p.age
        hits += 1
line = "a,bb,ccc,dddd"
parts = 0
for _ in range(200000):
    parts += len(line.split(","))
print(total, hits, parts)
