/* Minimal Tauri IPC shim: lets the unchanged upstream UI talk to the local Rust server over HTTP. */
(function () {
  var cbs = {}, listeners = {}, nextId = 1, since = null;
  var TOKEN = window.__QRTT_TOKEN__ || '';
  // Every request carries the per-run token; a page from another origin never gets it.
  var _fetch = window.fetch;
  window.fetch = function (u, o) {
    o = o || {};
    var h = {};
    if (o.headers) { if (typeof o.headers.forEach === 'function' && !Array.isArray(o.headers)) { o.headers.forEach(function (v, k) { h[k] = v; }); } else { Object.assign(h, o.headers); } }
    h['X-Qrtt-Token'] = TOKEN;
    o.headers = h;
    return _fetch(u, o);
  };
  async function ipc(cmd, args) {
    var r = await fetch('/ipc/' + encodeURIComponent(cmd), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(args || {}) });
    var j = await r.json().catch(function () { return null; });
    if (!r.ok) throw (j && j.__error) || ('IPC ' + cmd + ' failed: HTTP ' + r.status);
    return j;
  }
  function pickFile(accept) {
    return new Promise(function (resolve) {
      var inp = document.createElement('input');
      inp.type = 'file'; if (accept) inp.accept = accept;
      inp.style.display = 'none'; document.body.appendChild(inp);
      inp.addEventListener('change', async function () {
        var f = inp.files && inp.files[0]; inp.remove();
        if (!f) return resolve(null);
        var r = await fetch('/upload?name=' + encodeURIComponent(f.name), { method: 'POST', body: f });
        var j = await r.json(); if (!r.ok) return resolve(null); resolve(j.path);
      });
      inp.addEventListener('cancel', function () { inp.remove(); resolve(null); });
      inp.click();
    });
  }
  async function pollLoop() {
    if (since === null) since = (await ipc('events_last')) || 0;
    for (;;) {
      try {
        var r = await fetch('/poll?since=' + since);
        var j = await r.json();
        since = j.last;
        (j.events || []).forEach(function (e) {
          (listeners[e.event] || []).forEach(function (l) {
            var cb = cbs[l.handler]; if (cb) cb({ event: e.event, id: e.id, payload: e.payload });
          });
        });
      } catch (err) { await new Promise(function (r) { setTimeout(r, 1000); }); }
    }
  }
  var polling = false;
  window.__TAURI_EVENT_PLUGIN_INTERNALS__ = { unregisterListener: function () {} };
  window.__TAURI_INTERNALS__ = {
    metadata: { currentWindow: { label: 'main' }, currentWebview: { windowLabel: 'main', label: 'main' } },
    transformCallback: function (cb, once) {
      var id = nextId++;
      cbs[id] = function (x) { if (once) delete cbs[id]; return cb && cb(x); };
      return id;
    },
    unregisterCallback: function (id) { delete cbs[id]; },
    convertFileSrc: function (p) { return '/asset?path=' + encodeURIComponent(p) + '&t=' + encodeURIComponent(TOKEN); },
    invoke: async function (cmd, args, options) {
      args = args || {};
      if (cmd === 'plugin:event|listen') {
        (listeners[args.event] = listeners[args.event] || []).push({ handler: args.handler, id: args.handler });
        if (!polling) { polling = true; pollLoop(); }
        return args.handler;
      }
      if (cmd === 'plugin:event|unlisten') {
        var l = listeners[args.event] || [];
        listeners[args.event] = l.filter(function (x) { return x.id !== args.eventId; });
        return null;
      }
      if (cmd === 'plugin:event|emit' || cmd === 'plugin:event|emit_to') return null;
      if (cmd === 'plugin:dialog|open') {
        var o = args.options || args;
        if (o.directory) return null;
        var exts = (o.filters || []).reduce(function (a, f) { return a.concat(f.extensions || []); }, []);
        return pickFile(exts.length ? exts.map(function (e) { return '.' + e; }).join(',') : '');
      }
      if (cmd === 'plugin:dialog|save') {
        var s = args.options || args;
        var name = String(s.defaultPath || 'export.json').split(/[\\/]/).pop();
        return ipc('dialog_save_path', { name: name });
      }
      if (cmd.indexOf('plugin:updater|') === 0 || cmd.indexOf('plugin:process|') === 0) throw 'not available in the local web build';
      if (cmd === 'save_file_to_path') {
        var res = await ipc(cmd, args);
        try {
          var rq = args.request || args;
          var fn = String(rq.path || 'export.json').split(/[\\/]/).pop();
          var u = URL.createObjectURL(new Blob([rq.content || ''], { type: 'application/json' }));
          var a = document.createElement('a'); a.href = u; a.download = fn; document.body.appendChild(a); a.click();
          setTimeout(function () { a.remove(); URL.revokeObjectURL(u); }, 1000);
        } catch (e) { console.warn('browser download failed', e); }
        return res;
      }
      return ipc(cmd, args);
    }
  };
  window.__TAURI__ = window.__TAURI__ || {};
})();
