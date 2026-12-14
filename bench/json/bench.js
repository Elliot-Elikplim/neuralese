// std.json benchmark, JavaScript side: JSON.stringify and JSON.parse in V8 (Node), written in C++.
const n = Number(process.argv[2]);
const doc = [];
for (let i = 0; i < n; i++) {
  doc.push({ id: i, name: `item ${i}`, price: i * 1.5 + 0.25, active: i % 2 === 0, tags: ["red", "large", null] });
}
let bestW = Infinity, bestR = Infinity, text = "";
for (let run = 0; run < 5; run++) {
  const t0 = process.hrtime.bigint();
  text = JSON.stringify(doc);
  const t1 = process.hrtime.bigint();
  const back = JSON.parse(text);
  const t2 = process.hrtime.bigint();
  if (back.length !== n) throw new Error("wrong length");
  bestW = Math.min(bestW, Number(t1 - t0) / 1e6);
  bestR = Math.min(bestR, Number(t2 - t1) / 1e6);
}
console.log(bestW, bestR, Buffer.byteLength(text));
