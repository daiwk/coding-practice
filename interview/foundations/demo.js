/* 页面与Node测试共用的纯计算；只在最后导出API，不联网、不保存用户输入。
 * 外层立即执行函数接收globalThis；浏览器写FoundationDemo，Node写module.exports。 */
(function (root) {
  "use strict";
  /** 检查number整数及含端点范围[minimum,maximum]；返回原数，非法抛RangeError。 */
  function integer(value, minimum, maximum) {
    if (!Number.isInteger(value) || value < minimum || value > maximum) {
      throw new RangeError(`expected integer ${minimum}..${maximum}`);
    }
    return value;
  }
  /** offset是已有缓存数0..16，length是本段查询数1..8，均为整数。
   * 返回boolean[length][offset+length]；行=query、列=key，true表示可读。
   * wrongOffset=true故意忽略前缀，供负对照，不是另一种合法缓存语义。
   */
  function causalMask(offset, length, wrongOffset = false) {
    integer(offset, 0, 16); integer(length, 1, 8);
    // 查询绝对位置offset+i；不是只在新片段左上角取下三角。
    return Array.from({length}, (_, i) => Array.from({length: offset + length},
      (_, j) => j <= (wrongOffset ? 0 : offset) + i));
  }
  /** 同长非空number[]分数与boolean[]可见性 -> 同长number[]概率。
   * 只允许有限分数；非法类型/长度抛TypeError，整行不可见返回全0。
   * JavaScript number为双精度；不改输入数组，只沿这一行候选归一化。
   */
  function softmax(scores, allowed) {
    if (!scores.length || scores.length !== allowed.length || scores.some(x => !Number.isFinite(x)) ||
        allowed.some(x => typeof x !== "boolean")) throw new TypeError("finite scores and bool mask required");
    const visible = scores.filter((_, i) => allowed[i]);
    if (!visible.length) return scores.map(() => 0);
    // max只看可见项；若被遮位置是极大值，也不能影响稳定平移或分母。
    const maximum = Math.max(...visible);
    const weights = scores.map((x, i) => allowed[i] ? Math.exp(x - maximum) : 0);
    const sum = weights.reduce((a,b) => a+b, 0);
    return weights.map(x => x/sum);
  }
  /** 用固定A=[5,6,2]、B=[7,2]模拟长度8装箱，不接收外部token。
   * isolate/boundary两个布尔开关分别控制跨文档可见性/跨边界标签，互不替代。
   * 返回对象：tokens/labels/segments/positions各8个整数，mask为8×8布尔表，
   * count为非-100标签个数。关闭开关故意注错；无DOM或其他副作用。
   */
  function packing(isolate = true, boundary = true) {
    const tokens = [5,6,2,7,2,0,0,0], segments = [0,0,0,1,1,-1,-1,-1];
    // 第4位置是B的EOS，不训练EOS_B→pad；只有A的EOS→B首词可被开关注入。
    const labels = tokens.map((_, i) => {
      if (segments[i] < 0 || i === 4) return -100;
      if (boundary && segments[i] !== segments[i+1]) return -100;
      return tokens[i+1];
    });
    const mask = segments.map((s,i) => segments.map((t,j) => s>=0 && t>=0 && j<=i && (!isolate || s===t)));
    return {tokens, labels, segments, positions: [0,1,2,0,1,0,0,0], mask,
      count: labels.filter(x => x!==-100).length};
  }
  /** n1/n2为两微批有效目标数（整数1..16），返回{correct:number,wrong:number}。
   * correct按目标数加权，wrong等权平均两个微批；非法计数由integer抛错。
   */
  function gradientMeans(n1, n2) {
    integer(n1,1,16); integer(n2,1,16);
    // 两个微批各自的每 token 平均梯度为 2 和 -1，不是示例模型实测。
    return {correct: (2*n1-n2)/(n1+n2), wrong: (2-1)/2};
  }
  const api = {causalMask, softmax, packing, gradientMeans};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.FoundationDemo = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
