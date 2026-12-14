xs = list(range(2000000))
k = 3
ys = list(map(lambda x: x * k + 1, xs))
evens = list(filter(lambda y: y % 2 == 0, ys))
total = 0
for y in evens:
    total = total + y % 1000
s = sorted([(i * 7919) % 200003 for i in range(200000)], key=lambda v: -v)
print(len(evens), total, s[0], s[199999])
