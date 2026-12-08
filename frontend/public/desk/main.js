import { $, api, action, notify } from "./client.js";

const BASE_LABELS = ["正面", "负面", "中性"];
const EMPTY_SCORE = "证据不足，待人工复核";

// 当前办理的这条判断。复核永远按它的 id 提交，绝不按文本匹配——同一段
// 文本可以产生多条预测，办理编号才是复核目标。
let current = null;
let recentItems = [];
let recentToken = 0;
let labelOptions = [];

function caseNumber(item) {
  return String(item && item.case_no != null ? item.case_no : item && item.id);
}

function ensureLabelOptions(...labels) {
  for (const label of [...labels, ...(current ? [current.reviewed] : [])]) {
    if (label && !labelOptions.includes(label)) labelOptions.push(label);
  }
  if (!labelOptions.length) labelOptions.push(...BASE_LABELS);
  const select = $("label");
  const previous = select.value;
  const options = [
    new Option("请选择主题", ""),
    ...labelOptions.map((text) => new Option(text, text)),
  ];
  // 已有人工标签即使不在当前字典里也要保留可选，兼容旧版本确认结果。
  if (previous && !labelOptions.includes(previous)) {
    options.push(new Option(previous, previous));
  }
  select.replaceChildren(...options);
  if (previous && options.some((option) => option.value === previous)) {
    select.value = previous;
  }
}

function renderCurrent() {
  if (!current) return;
  $("result").hidden = false;
  $("case-no").textContent = `办理编号：${caseNumber(current)}`;
  $("prediction").textContent =
    `${current.suggested || EMPTY_SCORE} · 样本相似度 ${Math.round((current.score || 0) * 100)}%`;
  $("example").textContent = current.example
    ? `相近样本：${current.example}`
    : "没有相同的文本特征";
  ensureLabelOptions(current.reviewed, current.suggested);
  const select = $("label");
  if (!select.value || current.reviewed) {
    select.value = current.reviewed || current.suggested || "";
  }
  $("review-target").textContent = current.reviewed
    ? `复核目标：办理编号 ${caseNumber(current)}（已复核：${current.reviewed}）`
    : `复核目标：办理编号 ${caseNumber(current)}`;
}

function select(item) {
  if (!item) return;
  current = item;
  renderCurrent();
  if (!item.reviewed) {
    $("label").value = item.suggested || "";
  }
  renderRecent();
}

function mergeItem(item) {
  const index = recentItems.findIndex((row) => String(row.id) === String(item.id));
  if (index >= 0) {
    recentItems[index] = { ...recentItems[index], ...item };
  } else {
    recentItems.unshift(item);
  }
  renderRecent();
}

function renderRecent() {
  const nodes = recentItems.map((row) => {
    const article = document.createElement("article");
    article.dataset.testid = `recent-${row.id}`;
    article.dataset.caseNo = caseNumber(row);
    if (current && String(current.id) === String(row.id)) {
      article.dataset.selected = "true";
      article.classList.add("selected");
    }
    const meta = document.createElement("small");
    meta.textContent = `办理编号 ${caseNumber(row)}`;
    const text = document.createElement("p");
    text.textContent = row.text;
    const open = document.createElement("button");
    open.type = "button";
    open.className = "secondary";
    open.dataset.testid = `open-${row.id}`;
    open.textContent = row.reviewed
      ? `查看复核 · ${row.reviewed}`
      : `复核 · ${row.suggested || "待判断"}`;
    open.onclick = () => select(row);
    article.append(meta, text, open);
    return article;
  });
  // 列表没读到内容时，已经交付的本条判断仍留在上面，值班员照样能复核。
  if (!nodes.length) {
    const empty = document.createElement("p");
    empty.textContent = "尚无反馈。";
    nodes.push(empty);
  }
  $("items").replaceChildren(...nodes);
}

function setListError(message) {
  const output = $("recent-error");
  output.textContent = message;
  output.classList.toggle("error", Boolean(message));
}

/**
 * 只负责历史列表。响应晚到或失败都不会改动当前选择，更不会触发预测。
 * 鉴权/中断后重试也只是再读一次列表。
 */
async function loadRecent() {
  const token = ++recentToken;
  try {
    const data = await api("/api/triage/recent");
    if (token !== recentToken) return; // 晚到的历史响应不能抢走当前选择
    if (!labelOptions.length) {
      labelOptions = [...(data.label_options || data.labels || BASE_LABELS)];
      ensureLabelOptions();
    }
    recentItems = data.items || [];
    // 历史响应可能早于本次预测落库；保留当前这条，别让刚交付的判断消失。
    if (current && !recentItems.some((row) => String(row.id) === String(current.id))) {
      recentItems.unshift({ ...current });
    }
    renderRecent();
    setListError("");
  } catch (error) {
    if (token !== recentToken) return;
    const detail = error instanceof Error ? error.message : "读取失败";
    setListError(
      `近期列表未就绪：${detail}。` +
        (current
          ? `本条判断已保存，办理编号 ${caseNumber(current)}，可以直接复核。`
          : "预测功能不受影响，仍可提交新的反馈。"),
    );
  }
}

function submitPrediction() {
  return action($("form"), "submit", async () => {
    const item = await api("/api/triage/predict", { text: $("message").value });
    // 预测一返回就先显示本条判断；历史列表慢或失败都不再拖住结果。
    if (!labelOptions.length) {
      labelOptions = [...(item.label_options || BASE_LABELS)];
    }
    ensureLabelOptions(item.reviewed, item.suggested);
    current = item;
    renderCurrent();
    mergeItem({ ...item, reviewed: item.reviewed || null });
    notify(`预测已保存，办理编号 ${caseNumber(item)}`);
    loadRecent().catch(() => {});
  });
}

function submitReview() {
  return action($("review"), "submit", async () => {
    if (!current) throw new Error("请先完成一次预测或从近期列表选择一条反馈");
    const target = current;
    const label = $("label").value;
    if (!label) throw new Error("请选择确认的主题");
    // 只提交一次、只按原标签提交；重复回执由服务端原样返回。
    const result = await api(`/api/triage/${target.id}/review`, { label });
    target.reviewed = result.reviewed ?? label;
    // 两处显示的办理编号都以这次提交的目标为准。
    if (current && String(current.id) === String(target.id)) renderCurrent();
    const existing = recentItems.find((row) => String(row.id) === String(target.id));
    if (existing) {
      existing.reviewed = target.reviewed;
      renderRecent();
    }
    notify(`复核已保存，办理编号 ${caseNumber(target)}，后续判断将使用该样本`);
    // 列表刷新与训练采纳分开：刷新失败不会把这次成功的复核报成失败。
    loadRecent().catch(() => {});
  });
}

$("retry-recent").addEventListener("click", () => {
  // 重试只补齐列表：不重新预测，不清掉当前选择或已保存的判断。
  loadRecent().catch(() => {});
});
$("refresh-recent").addEventListener("click", () => {
  loadRecent().catch(() => {});
});

submitPrediction();
submitReview();

loadRecent().catch(() => {
  setListError("近期列表未就绪：首次加载失败，预测功能不受影响。");
});
