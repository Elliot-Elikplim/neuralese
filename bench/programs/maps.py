counts = {}
for i in range(1000000):
    w = "w" + str((i * 7919) % 50000)
    counts[w] = counts.get(w, 0) + 1
squares = {}
for i in range(1000000):
    squares[i] = i * i
total = 0
for i in range(1000000):
    if i % 2 == 0:
        del squares[i]
for i in range(1000000):
    total += squares.get(i, 0) % 1000
print(len(counts), counts["w0"], len(squares), total)
