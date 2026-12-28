/* Pure functions shared by the static page and Node tests. No network/storage. */
(function (root) {
  "use strict";
  function integer(value, minimum, maximum) {
    if (!Number.isInteger(value) || value < minimum || value > maximum) {
      throw new RangeError(`expected integer ${minimum}..${maximum}`);
    }
    return value;
  }
  function causalMask(offset, length, wrongOffset = false) {
    integer(offset, 0, 16); integer(length, 1, 8);
    return Array.from({length}, (_, i) => Array.from({length: offset + length},
      (_, j) => j <= (wrongOffset ? 0 : offset) + i));
  }
  function softmax(scores, allowed) {
    if (!scores.length || scores.length !== allowed.length || scores.some(x => !Number.isFinite(x)) ||
        allowed.some(x => typeof x !== "boolean")) throw new TypeError("finite scores and bool mask required");
    const visible = scores.filter((_, i) => allowed[i]);
    if (!visible.length) return scores.map(() => 0);
    const maximum = Math.max(...visible);
    const weights = scores.map((x, i) => allowed[i] ? Math.exp(x - maximum) : 0);
    const sum = weights.reduce((a,b) => a+b, 0);
    return weights.map(x => x/sum);
  }
  function packing(isolate = true, boundary = true) {
    const tokens = [5,6,2,7,2,0,0,0], segments = [0,0,0,1,1,-1,-1,-1];
    const labels = tokens.map((_, i) => {
      if (segments[i] < 0 || i === 4) return -100;
      if (boundary && segments[i] !== segments[i+1]) return -100;
      return tokens[i+1];
    });
    const mask = segments.map((s,i) => segments.map((t,j) => s>=0 && t>=0 && j<=i && (!isolate || s===t)));
    return {tokens, labels, segments, positions: [0,1,2,0,1,0,0,0], mask,
      count: labels.filter(x => x!==-100).length};
  }
  function gradientMeans(n1, n2) {
    integer(n1,1,16); integer(n2,1,16);
    // 两个微批各自的每 token 平均梯度为 2 和 -1，不是示例模型实测。
    return {correct: (2*n1-n2)/(n1+n2), wrong: (2-1)/2};
  }
  const api = {causalMask, softmax, packing, gradientMeans};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.FoundationDemo = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
