/* Trạng thái tải cho form tìm kiếm — không phụ thuộc thư viện ngoài. */
(() => {
  const form = document.querySelector(".search-form");
  const loading = document.getElementById("loading");
  if (!form || !loading) {
    return;
  }

  form.addEventListener("submit", () => {
    const input = form.querySelector('input[name="q"]');
    if (input && !input.value.trim()) {
      return;
    }

    loading.hidden = false;
    document.body.classList.add("is-loading");

    const submit = form.querySelector('button[type="submit"]');
    if (submit) {
      submit.disabled = true;
      submit.textContent = "Đang tìm…";
    }
  });
})();
