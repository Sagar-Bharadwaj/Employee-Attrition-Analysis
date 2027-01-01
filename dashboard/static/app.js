const tip = document.getElementById("tip");
function show(el, x, y) {
  tip.textContent = el.dataset.tip;
  tip.hidden = false;
  tip.style.left = Math.min(x + 12, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.max(y - tip.offsetHeight - 10, 8) + "px";
}
document.querySelectorAll("[data-tip]").forEach(el => {
  el.addEventListener("mousemove", e => show(el, e.clientX, e.clientY));
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); show(el, r.left, r.top); });
  ["mouseleave", "blur"].forEach(n => el.addEventListener(n, () => { tip.hidden = true; }));
});

const form = document.querySelector("form[data-links]");
if (form) {
  const links = JSON.parse(form.dataset.links);
  const derivedBySource = {
    JobTitle: ["DepartmentName", "FunctionGroup", "JobLevel", "Exempt"],
    LocationName: ["State", "Region"],
  };
  form.addEventListener("change", e => {
    const fields = derivedBySource[e.target.name];
    if (!fields) return;
    const fixed = links[e.target.name] && links[e.target.name][e.target.value];
    fields.forEach(name => {
      const output = form.querySelector(`[data-derived="${name}"]`);
      if (!output) return;
      if (!fixed) {
        output.textContent = "–";
      } else {
        const value = fixed[name];
        output.textContent = typeof value === "boolean" ? (value ? "True" : "False") : value;
      }
    });
  });
}

document.querySelectorAll("form[data-status-form]").forEach(statusForm => {
  const select = statusForm.querySelector('select[name="status"]');
  const field = statusForm.querySelector("[data-approval-field]");
  if (!select || !field) return;
  const input = field.querySelector('input[name="approved_by"]');
  const sync = () => {
    const needsApproval = select.value === "Approved";
    field.hidden = !needsApproval;
    if (input) {
      input.required = needsApproval;
      if (!needsApproval) input.value = "";
    }
  };
  sync();
  select.addEventListener("change", sync);
});
