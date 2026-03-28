/* ============================================================
   Policy Intelligence And Conflict Resolution System — Application Logic
   Auth → Portal routing → Admin → Reviewer → Community
   ============================================================ */

const API = '/api/v1';
let _token = localStorage.getItem('piq_token') || null;
let _user = JSON.parse(localStorage.getItem('piq_user') || 'null');
let _currentVersionId = null;
let _currentSummaryId = null;
let _currentPolicyId = null;

/* ── HTTP helpers ── */
async function http(method, path, body, isForm = false) {
    const headers = {};
    if (_token) headers['Authorization'] = `Bearer ${_token}`;
    if (!isForm) headers['Content-Type'] = 'application/json';

    const opts = { method, headers };
    if (body) opts.body = isForm ? body : JSON.stringify(body);

    try {
        const res = await fetch(API + path, opts);
        const ct = res.headers.get('content-type') || '';
        const data = ct.includes('json') ? await res.json() : await res.text();
        if (!res.ok) throw new Error(data?.detail || JSON.stringify(data) || `HTTP ${res.status}`);
        return data;
    } catch (err) {
        throw err;
    }
}
const api = {
    get: (p) => http('GET', p),
    post: (p, b) => http('POST', p, b),
    delete: (p) => http('DELETE', p),
    form: (p, fd) => http('POST', p, fd, true),
};

/* ── Loader bar ── */
const bar = document.createElement('div');
bar.id = 'loaderBar'; bar.style.width = '0';
document.body.prepend(bar);
let _loadN = 0;
function loadStart() { _loadN++; bar.style.width = '60%'; }
function loadEnd() { if (--_loadN <= 0) { bar.style.width = '100%'; setTimeout(() => { bar.style.width = '0'; }, 300); } }

/* ── Toast ── */
const toastEl = document.getElementById('toast');
let _toastT;
function toast(msg, type = '') {
    clearTimeout(_toastT);
    toastEl.textContent = msg;
    toastEl.className = `toast ${type}`;
    toastEl.classList.remove('hidden');
    _toastT = setTimeout(() => toastEl.classList.add('hidden'), 3500);
}

/* ── Button spinner ── */
function setLoading(btnId, loading, text = '') {
    const b = document.getElementById(btnId);
    if (!b) return;
    b.disabled = loading;
    b.innerHTML = loading
        ? `<span class="spin"></span>`
        : `<span class="btn-text">${text || b.dataset.label || b.textContent}</span>`;
}

/* ============================================================
   AUTH
   ============================================================ */
function switchAuthTab(tab) {
    document.getElementById('loginForm').classList.toggle('hidden', tab !== 'login');
    document.getElementById('registerForm').classList.toggle('hidden', tab !== 'register');
    document.getElementById('loginTabBtn').classList.toggle('active', tab === 'login');
    document.getElementById('registerTabBtn').classList.toggle('active', tab === 'register');
    document.getElementById('authError').classList.add('hidden');
}

async function doLogin(e) {
    e.preventDefault();
    setLoading('loginBtn', true);
    document.getElementById('authError').classList.add('hidden');
    try {
        const res = await fetch(API + '/auth/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                email: document.getElementById('loginEmail').value.trim(),
                password: document.getElementById('loginPassword').value,
            }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(
            typeof data.detail === 'string' ? data.detail :
                Array.isArray(data.detail) ? data.detail.map(d => d.msg).join('; ') :
                    'Login failed'
        );
        _token = data.access_token;
        localStorage.setItem('piq_token', _token);
        await fetchMe();
        onLoggedIn();
    } catch (err) {
        showAuthError(err.message || String(err));
    } finally {
        setLoading('loginBtn', false, 'Sign In');
    }
}

async function doRegister(e) {
    e.preventDefault();
    setLoading('registerBtn', true);
    document.getElementById('authError').classList.add('hidden');
    try {
        await api.post('/auth/register', {
            full_name: document.getElementById('regName').value,
            username: document.getElementById('regUsername').value,
            email: document.getElementById('regEmail').value,
            password: document.getElementById('regPassword').value,
        });
        toast('Account created! Please sign in.', 'success');
        switchAuthTab('login');
    } catch (err) {
        showAuthError(err.message);
    } finally {
        setLoading('registerBtn', false, 'Create Account');
    }
}

async function fetchMe() {
    const me = await api.get('/auth/me');
    _user = me;
    localStorage.setItem('piq_user', JSON.stringify(me));
}

function showAuthError(msg) {
    const el = document.getElementById('authError');
    el.textContent = '⚠ ' + (typeof msg === 'string' ? msg : String(msg));
    el.classList.remove('hidden');
}

function onLoggedIn() {
    // roles is string[] e.g. ['admin', 'community_user']
    const roles = (_user?.roles || []).map(r => (typeof r === 'string' ? r : r.name || '').toLowerCase());
    const role = roles[0] || 'community_user';
    document.getElementById('navUser').classList.remove('hidden');
    document.getElementById('userBadge').textContent = `${_user?.username || '?'} · ${role}`;

    // Build nav tabs based on role
    const tabs = document.getElementById('navTabs');
    tabs.innerHTML = '';
    const portals = [];
    const hasRole = (...check) => check.some(r => roles.some(ur => ur.includes(r)));
    if (hasRole('admin', 'super_admin')) portals.push(['admin', '⚙ Admin']);
    if (hasRole('reviewer', 'admin', 'super_admin', 'community_user')) portals.push(['reviewer', '✍ Summarize']);
    portals.push(['community', '🌐 Community']);

    portals.forEach(([v, label]) => {
        const btn = document.createElement('button');
        btn.className = 'nav-tab';
        btn.textContent = label;
        btn.dataset.view = v;
        btn.onclick = () => { showView(v); setActiveTab(btn); };
        tabs.appendChild(btn);
    });

    const firstView = portals[0][0];
    showView(firstView);
    setActiveTab(tabs.querySelector(`[data-view="${firstView}"]`));
    if (firstView === 'admin') loadPolicies();
    if (firstView === 'community') loadCommunityPolicies();
}

function setActiveTab(btn) {
    document.querySelectorAll('.nav-tab').forEach(b => b.classList.remove('active'));
    btn?.classList.add('active');
}

function logout() {
    _token = null; _user = null;
    localStorage.removeItem('piq_token');
    localStorage.removeItem('piq_user');
    document.getElementById('navUser').classList.add('hidden');
    document.getElementById('navTabs').innerHTML =
        `<button class="nav-tab active" data-view="login" onclick="showView('login')">Login</button>`;
    showView('login');
}

function showView(name) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    const el = document.getElementById(`view-${name}`);
    if (el) el.classList.add('active');
}

/* ============================================================
   ADMIN PORTAL
   ============================================================ */

/* File drop */
function handleFileDrop(e) {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f) selectFile(f);
}
function handleFileSelect(e) {
    const f = e.target.files[0];
    if (f) selectFile(f);
}
function selectFile(f) {
    document.getElementById('fileDropLabel').textContent = `📎 ${f.name} (${(f.size / 1024).toFixed(0)}KB)`;
}

async function uploadPolicy(e) {
    e.preventDefault();
    const fileInput = document.getElementById('policyFile');
    if (!fileInput.files[0]) { toast('Select a file first', 'error'); return; }

    const fd = new FormData();
    fd.append('file', fileInput.files[0]);
    fd.append('title', document.getElementById('policyTitle').value);
    fd.append('organisation', document.getElementById('policyOrg').value);
    fd.append('tags', '');

    document.getElementById('uploadBtn').disabled = true;
    document.getElementById('uploadBtn').textContent = 'Uploading…';
    loadStart();
    try {
        const res = await api.form('/policies/upload', fd);
        const box = document.getElementById('uploadResult');
        box.classList.remove('hidden', 'error');
        box.classList.add('success');
        box.textContent = `✓ Policy "${res.title}" uploaded\nVersion ID: ${res.version_id}`;
        _currentVersionId = res.version_id;
        document.getElementById('analyseVersionId').value = _currentVersionId;
        document.getElementById('summaryVersionId').value = _currentVersionId;
        toast('Policy uploaded!', 'success');
        loadPolicies();
    } catch (err) {
        const box = document.getElementById('uploadResult');
        box.classList.remove('hidden', 'success'); box.classList.add('error');
        box.textContent = '✗ ' + err.message;
        toast(err.message, 'error');
    } finally {
        loadEnd();
        document.getElementById('uploadBtn').disabled = false;
        document.getElementById('uploadBtn').textContent = 'Upload & Extract';
    }
}

async function loadPolicies() {
    const list = document.getElementById('policiesList');
    list.innerHTML = '<p class="muted">Loading…</p>';
    loadStart();
    try {
        const res = await api.get('/policies/?skip=0&limit=20');
        const policies = res.items || res;
        if (!policies.length) { list.innerHTML = '<p class="muted">No policies yet.</p>'; return; }
        list.innerHTML = policies.map(p => `
      <div class="list-item" style="flex-direction:row; justify-content:space-between; align-items:flex-start;">
        <div onclick="selectPolicy('${p.id}','${p.latest_version_id || ''}')" style="flex:1;">
          <span class="item-title" style="display:block;">${p.title}</span>
          <span class="item-meta" style="display:block;">${p.organisation || '—'} · ${p.status}</span>
          <span class="item-meta mt-1" style="display:block; font-size:0.7rem; color:#a1a1aa;">
             ID: ${p.id}<br>Ver: ${p.latest_version_id || 'N/A'}
          </span>
        </div>
        <button class="btn btn-sm btn-ghost" onclick="event.stopPropagation(); deletePolicy('${p.id}')" style="color:var(--danger); font-size:1.2rem; padding:4px;">🗑️</button>
      </div>
    `).join('');
    } catch (err) {
        list.innerHTML = `<p class="muted">Error: ${err.message}</p>`;
    } finally { loadEnd(); }
}

window.deletePolicy = async function (id) {
    if (!confirm("Are you sure you want to delete this policy?")) return;
    try {
        await api.delete('/policies/' + id);
        toast("Policy deleted", "success");
        loadPolicies();
    } catch (e) {
        toast("Error deleting policy: " + e.message, "error");
    }
}

function selectPolicy(policyId, versionId) {
    if (versionId) {
        _currentVersionId = versionId;
        document.getElementById('analyseVersionId').value = versionId;
        document.getElementById('summaryVersionId').value = versionId;
        toast(`Version ${versionId.slice(0, 8)}… selected`);
    }
}

async function runSegment() {
    const vid = document.getElementById('analyseVersionId').value.trim();
    if (!vid) { toast('Enter a version ID', 'error'); return; }
    loadStart();
    try {
        const res = await api.post(`/policies/versions/${vid}/segment`, { method: 'rule_based' });
        showAnalyseResult(`✓ Segmented ${res.clauses_created || res.clause_count} clauses`, 'success');
        toast(`Segmented ${res.clauses_created || res.clause_count} clauses`, 'success');
    } catch (err) {
        showAnalyseResult('✗ ' + err.message, 'error');
        toast(err.message, 'error');
    } finally { loadEnd(); }
}

async function runEmbed() {
    const vid = document.getElementById('analyseVersionId').value.trim();
    if (!vid) { toast('Enter a version ID', 'error'); return; }
    loadStart();
    try {
        const res = await api.post(`/embeddings/${vid}/embed`, {});
        showAnalyseResult(`✓ Embedding started (task: ${res.task_id || 'bg'})`, 'success');
        toast('Embedding queued', 'success');
    } catch (err) {
        showAnalyseResult('✗ ' + err.message, 'error');
        toast(err.message, 'error');
    } finally { loadEnd(); }
}

async function runAnalyse() {
    const vid = document.getElementById('analyseVersionId').value.trim();
    if (!vid) { toast('Enter a version ID', 'error'); return; }
    _currentVersionId = vid;
    loadStart();
    try {
        const res = await api.post(`/conflicts/${vid}/analyse`, {
            t_duplicate: parseFloat(document.getElementById('tDup').value),
            t_modified: parseFloat(document.getElementById('tMod').value),
            overwrite: true,
        });
        showAnalyseResult(
            `✓ Analysis complete\n  Clauses: ${res.total_clauses}\n  Pairs checked: ${res.pairs_checked}\n  Duplicates: ${res.duplicate}\n  Modified: ${res.modified}\n  Latency: ${res.total_latency_ms}ms`,
            'success'
        );
        toast('Analysis complete!', 'success');
        loadConflicts();
    } catch (err) {
        showAnalyseResult('✗ ' + err.message, 'error');
        toast(err.message, 'error');
    } finally { loadEnd(); }
}

function showAnalyseResult(text, type = '') {
    const box = document.getElementById('analyseResult');
    box.classList.remove('hidden', 'success', 'error');
    if (type) box.classList.add(type);
    box.textContent = text;
}

async function loadConflicts() {
    const vid = _currentVersionId || document.getElementById('analyseVersionId').value.trim();
    if (!vid) return;
    const filter = document.getElementById('conflictFilter').value;
    const wrap = document.getElementById('conflictsTable');
    wrap.innerHTML = '<p class="muted">Loading…</p>';
    loadStart();
    try {
        let url = `/conflicts/${vid}?limit=50`;
        if (filter) url += `&conflict_type=${filter}`;
        const records = await api.get(url);
        if (!records.length) { wrap.innerHTML = '<p class="muted">No conflicts found.</p>'; return; }
        wrap.innerHTML = `
      <table>
        <thead><tr>
          <th>Type</th>
          <th>Source Clause</th>
          <th>Target Clause</th>
          <th>Similarity</th>
        </tr></thead>
        <tbody>${records.map(r => `
          <tr>
            <td><span class="badge badge-${r.conflict_type.slice(0, 3)}">${r.conflict_type}</span></td>
            <td class="mono">${r.source_clause_id.slice(0, 8)}…</td>
            <td class="mono">${r.target_clause_id.slice(0, 8)}…</td>
            <td>${(r.similarity_score * 100).toFixed(1)}%</td>
          </tr>`).join('')}
        </tbody>
      </table>`;
    } catch (err) {
        wrap.innerHTML = `<p class="muted">Error: ${err.message}</p>`;
    } finally { loadEnd(); }
}

/* ============================================================
   REVIEWER PORTAL
   ============================================================ */

async function generateSummary() {
    const vid = document.getElementById('summaryVersionId').value.trim();
    if (!vid) { toast('Enter a version ID', 'error'); return; }
    loadStart();
    try {
        const res = await api.post(`/summaries/${vid}/generate`, {
            method: document.getElementById('summaryMethod').value,
            overwrite: true,
        });
        _currentSummaryId = res.id;
        renderSummaryPreview(res);
        showSummaryResult(`✓ Summary generated via ${res.method}\n  Method: ${res.method}\n  Status: ${res.status}`, 'success');
        toast('Summary generated!', 'success');
    } catch (err) {
        showSummaryResult('✗ ' + err.message, 'error');
        toast(err.message, 'error');
    } finally { loadEnd(); }
}

async function fetchSummary() {
    const vid = document.getElementById('summaryVersionId').value.trim();
    if (!vid) { toast('Enter a version ID', 'error'); return; }
    loadStart();
    try {
        const res = await api.get(`/summaries/${vid}`);
        _currentSummaryId = res.id;
        renderSummaryPreview(res);
        showSummaryResult(`✓ Fetched summary (${res.method})\n  Approved: ${res.is_approved}`, 'success');
    } catch (err) {
        showSummaryResult('✗ ' + err.message, 'error');
        toast(err.message, 'error');
    } finally { loadEnd(); }
}

function renderSummaryPreview(s) {
    const preview = document.getElementById('summaryPreview');
    const pros = (s.pros || []);
    const cons = (s.cons || []);
    const keyClauses = (s.key_clauses || []);

    preview.innerHTML = `
    <div class="summary-section">
      <h4>Overview</h4>
      <p class="summary-body">${s.overview || '<em>No overview generated.</em>'}</p>
    </div>
    ${pros.length ? `<div class="summary-section">
      <h4>Advantages</h4>
      <ul class="pros-list">${pros.map(p => `<li>${p}</li>`).join('')}</ul>
    </div>` : ''}
    ${cons.length ? `<div class="summary-section">
      <h4>Risks / Disadvantages</h4>
      <ul class="cons-list">${cons.map(c => `<li>${c}</li>`).join('')}</ul>
    </div>` : ''}
    ${keyClauses.length ? `<div class="summary-section">
      <h4>Key Clauses</h4>
      ${keyClauses.map(kc => `<div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:8px;padding:10px;margin-bottom:8px;font-size:0.8rem;">
        <strong>Clause ${kc.order_index}</strong> — ${kc.reason || ''}
        <p style="color:#a1a1aa;margin-top:4px;">${(kc.text || '').slice(0, 200)}…</p>
      </div>`).join('')}
    </div>` : ''}
  `;

    const panel = document.getElementById('approvePanel');
    // Only show approve panel for admin / reviewer roles
    const userRoles = (_user?.roles || []).map(r => (typeof r === 'string' ? r : r.name || '').toLowerCase());
    const canApprove = userRoles.some(r => ['admin', 'super_admin', 'reviewer'].includes(r));
    if (!canApprove) {
        panel.classList.add('hidden');
    } else if (_currentSummaryId && !s.is_approved) {
        panel.classList.remove('hidden');
        document.getElementById('approveStatus').textContent = '';
    } else if (s.is_approved) {
        panel.classList.remove('hidden');
        panel.querySelector('button').disabled = true;
        document.getElementById('approveStatus').textContent = '✓ Already approved';
    }
}

function showSummaryResult(text, type = '') {
    const box = document.getElementById('summaryResult');
    box.classList.remove('hidden', 'success', 'error');
    if (type) box.classList.add(type);
    box.textContent = text;
}

async function approveSummary() {
    if (!_currentSummaryId) { toast('No summary loaded', 'error'); return; }
    loadStart();
    try {
        await api.post(`/summaries/${_currentSummaryId}/approve`, {});
        toast('Summary approved!', 'success');
        document.getElementById('approveStatus').textContent = '✓ Approved';
        document.getElementById('approvePanel').querySelector('button').disabled = true;
    } catch (err) {
        toast(err.message, 'error');
    } finally { loadEnd(); }
}

/* ============================================================
   COMMUNITY PORTAL
   ============================================================ */

async function loadCommunityPolicies() {
    const list = document.getElementById('communityPoliciesList');
    list.innerHTML = '<p class="muted">Loading…</p>';
    loadStart();
    try {
        const res = await api.get('/policies/?skip=0&limit=20');
        const policies = res.items || res;
        if (!policies.length) { list.innerHTML = '<p class="muted">No policies available.</p>'; return; }
        list.innerHTML = policies.map(p => `
      <div class="list-item" onclick="openCommunityPolicy('${p.id}','${p.latest_version_id || ''}','${p.title}')">
        <span class="item-title">${p.title}</span>
        <span class="item-meta">${p.organisation || 'Unknown org'} · ${new Date(p.created_at).toLocaleDateString()}</span>
      </div>
    `).join('');
    } catch (err) {
        list.innerHTML = `<p class="muted">Error: ${err.message}</p>`;
    } finally { loadEnd(); }
}

async function openCommunityPolicy(policyId, versionId, title) {
    _currentPolicyId = policyId;
    _currentVersionId = versionId;

    // Mark selected
    document.querySelectorAll('#communityPoliciesList .list-item').forEach(el => el.style.borderColor = '');
    event?.target?.closest('.list-item')?.style.setProperty('border-color', 'var(--primary)');

    const content = document.getElementById('communityContent');
    content.innerHTML = '<p class="muted">Loading summary…</p>';
    loadStart();

    try {
        const summary = await api.get(`/summaries/${versionId}`);
        const pros = (summary.pros || []);
        const cons = (summary.cons || []);
        content.innerHTML = `
      <div style="margin-bottom:12px">
        <span class="badge ${summary.is_approved ? 'badge-new' : 'badge-mod'}">${summary.is_approved ? 'Approved' : 'Pending Approval'}</span>
        <span class="badge badge-mod ml-1">${summary.method}</span>
      </div>
      <div class="summary-section" style="margin-bottom:12px">
        <h4>Overview</h4>
        <p class="summary-body">${summary.overview || '<em>Not available.</em>'}</p>
      </div>
      ${pros.length ? `<div class="summary-section" style="margin-bottom:8px"><h4>Pros</h4><ul class="pros-list">${pros.map(p => `<li>${p}</li>`).join('')}</ul></div>` : ''}
      ${cons.length ? `<div class="summary-section"><h4>Cons</h4><ul class="cons-list">${cons.map(c => `<li>${c}</li>`).join('')}</ul></div>` : ''}
    `;
        document.getElementById('commentSection').classList.remove('hidden');
        loadComments(policyId);
    } catch (err) {
        content.innerHTML = `<p class="muted">No approved summary yet. ${err.message.includes('404') ? 'Not generated yet.' : err.message}</p>`;
        document.getElementById('commentSection').classList.remove('hidden');
        loadComments(policyId);
    } finally { loadEnd(); }
}

async function loadComments(policyId) {
    const list = document.getElementById('commentsList');
    list.innerHTML = '<p class="muted">Loading comments…</p>';
    try {
        const res = await api.get(`/community/comments?policy_id=${policyId}&limit=20`);
        const comments = res.items || res || [];
        if (!comments.length) { list.innerHTML = '<p class="muted">No comments yet. Be the first!</p>'; return; }
        list.innerHTML = comments.map(c => `
      <div class="comment-item">
        <div class="comment-meta">@${c.author_username || 'user'} · ${new Date(c.created_at).toLocaleDateString()}</div>
        <div class="comment-body">${c.body}</div>
        <div class="comment-actions">
          <button class="vote-btn" onclick="castVote('comment','${c.id}','upvote')">▲ ${c.upvotes || 0}</button>
          <button class="vote-btn" onclick="castVote('comment','${c.id}','downvote')">▼ ${c.downvotes || 0}</button>
        </div>
      </div>
    `).join('');
    } catch (err) {
        list.innerHTML = `<p class="muted">Comments unavailable.</p>`;
    }
}

async function postComment(e) {
    e.preventDefault();
    if (!_currentPolicyId) { toast('Select a policy first', 'error'); return; }
    const body = document.getElementById('commentBody').value.trim();
    if (!body) return;
    loadStart();
    try {
        await api.post('/community/comments', {
            policy_id: _currentPolicyId,
            body,
        });
        document.getElementById('commentBody').value = '';
        toast('Comment posted!', 'success');
        loadComments(_currentPolicyId);
    } catch (err) {
        toast(err.message, 'error');
    } finally { loadEnd(); }
}

async function castVote(target, targetId, voteType) {
    try {
        await api.post('/community/votes', { target, target_id: targetId, vote_type: voteType });
        toast('Vote recorded!', 'success');
        if (_currentPolicyId) loadComments(_currentPolicyId);
    } catch (err) {
        toast(err.message, 'error');
    }
}

/* ============================================================
   INIT
   ============================================================ */
(function init() {
    if (_token && _user) {
        fetchMe().then(onLoggedIn).catch(() => {
            // Token expired
            logout();
        });
    } else {
        showView('login');
    }
})();
