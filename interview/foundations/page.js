(function () {
  "use strict";
  const D = globalThis.FoundationDemo;
  const el = id => document.getElementById(id);
  function table(target, rows) {
    target.replaceChildren();
    const caption = document.createElement("caption");
    caption.textContent = "行=query，列=key；1可见，0屏蔽";
    target.append(caption);
    const head = document.createElement("tr");
    ["q / k", ...rows[0].map((_, j) => j)].forEach(label => {
      const th = document.createElement("th"); th.textContent = label; th.scope="col"; head.append(th);
    });
    target.append(head);
    rows.forEach((row, i) => {
      const tr = document.createElement("tr"), th = document.createElement("th");
      th.textContent = i; th.scope="row"; tr.append(th);
      row.forEach(value => {
        const td = document.createElement("td"); td.textContent = value ? "1" : "0";
        td.className = value ? "visible" : "blocked"; tr.append(td);
      });
      target.append(tr);
    });
  }
  function attention() {
    const c = Number(el("offset").value), t = Number(el("chunk").value), wrong = el("wrong-offset").checked;
    const mask = D.causalMask(c,t,wrong);
    table(el("cache-mask"), mask);
    const counts = mask.map(row => row.filter(Boolean).length);
    // Q/K=0 时每个可见 key 等权，V_j=j，直接得到可手算的读出。
    const means = mask.map(row => row.reduce((s,x,j) => s+(x?j:0),0)/row.filter(Boolean).length);
    el("mask-result").textContent = `C=${c}, T=${t}, S=${c+t}；每行可见数 [${counts.join(", ")}]。`+
      `Q/K=0、Vⱼ=j 时输出 [${means.map(x=>x.toFixed(2)).join(", ")}]。`+
      (wrong && c>0 ? " 错误模式：忽略缓存偏移，丢失合法前缀。" : " 与 j ≤ C+i 契约一致。");
    const p = D.softmax([10000,10001], el("empty-row").checked ? [false,false] : [true,true]);
    el("softmax-result").textContent = `稳定概率 [${p.map(x=>x.toFixed(6)).join(", ")}]；`+
      (el("empty-row").checked ? "全屏蔽行按接口约定为0，不是均匀分布。" : "直接 exp(10000) 会溢出；先减最大值。");
  }
  function packing() {
    const isolate=el("isolate").checked, boundary=el("boundary").checked;
    const p = D.packing(isolate,boundary);
    table(el("pack-mask"),p.mask);
    el("pack-result").textContent = `tokens    [${p.tokens.join(", ")}]\nlabels    [${p.labels.join(", ")}]\n`+
      `positions [${p.positions.join(", ")}]\n有效目标 ${p.count} 个；独立文档正确目标数为3。\n`+
      (!isolate ? "上下文错误：B 的 query 可读取 A。\n" : "上下文：跨文档不可见。\n")+
      (!boundary ? "监督错误：EOS_A 的 label=7，跨越文档边界。" : "监督：文档最后位置不参与损失。");
    if (!el("count-one").checkValidity() || !el("count-two").checkValidity() ||
        el("count-one").value === "" || el("count-two").value === "") {
      el("gradient-result").textContent = "请输入1到16之间的整数有效目标数。";
      return;
    }
    const n1=Number(el("count-one").value), n2=Number(el("count-two").value);
    const g=D.gradientMeans(n1,n2);
    el("gradient-result").textContent = `微批目标数 (${n1}, ${n2})；正确窗口梯度 = (2×${n1} − ${n2}) / ${n1+n2} = ${g.correct.toFixed(4)}；`+
      `错误 mean-of-means = (2−1)/2 = ${g.wrong.toFixed(4)}。`+
      (n1===n2 ? " 等长时碰巧一致，不能据此验证变长场景。" : " 这不是数值噪声，而是优化目标权重改变。");
  }
  document.querySelectorAll("#attention-demo input, #attention-demo select").forEach(input=>input.addEventListener("change",attention));
  document.querySelectorAll("#packing-demo input").forEach(input=>input.addEventListener("change",packing));
  el("quiz").addEventListener("submit",event=>{
    event.preventDefault();
    const chosen = new FormData(event.currentTarget).get("answer");
    el("quiz-result").textContent = chosen === "both" ?
      "回答正确：attention mask 决定可以读什么，loss mask 决定优化什么；EOS 不会自动实现这两件事。再用替换 A 后 B logits 不变来验证。" :
      "还不够：独立文档语义同时要求块对角因果可见性和同文档 next-token 标签。只改一个 mask，会留下另一条错误路径。";
  });
  attention(); packing();
})();
