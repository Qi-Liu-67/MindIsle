(function () {
  MI.$$('[data-setting]').forEach((input) => {
    input.addEventListener('change', async () => {
      try {
        const data = await MI.api('/api/settings', {
          method: 'POST',
          body: { [input.dataset.setting]: input.checked ? 1 : 0 }
        });
        if (data.ok) MI.toast('设置已保存');
      } catch (error) {
        MI.toast(error.message, 'error');
        input.checked = !input.checked;
      }
    });
  });

  const reset = document.getElementById('reset-data');
  if (reset) {
    reset.addEventListener('click', async () => {
      MI.setBusy(reset, true, '清理中…');
      try {
        await MI.api('/api/data/reset', { method: 'POST', body: {} });
        MI.toast('已清空本机数据');
        window.setTimeout(() => window.location.reload(), 600);
      } catch (error) {
        MI.toast(error.message, 'error');
        MI.setBusy(reset, false);
      }
    });
  }
  const del = document.getElementById('delete-account');
  if (del) {
    del.addEventListener('click', async () => {
      const password = document.getElementById('delete-password').value;
      if (!password) {
        MI.toast('请先输入当前密码', 'error');
        return;
      }
      MI.setBusy(del, true, '注销中…');
      try {
        const data = await MI.api('/api/account/delete', {
          method: 'POST',
          body: { password }
        });
        window.location.href = data.redirect || '/login';
      } catch (error) {
        MI.toast(error.message, 'error');
        MI.setBusy(del, false);
      }
    });
  }
})();
