// Drives the real application end to end and saves screenshots to docs/screenshots/.
// Uses a throw-away instance directory and a random one-time password; nothing
// from this run is kept except the PNGs.   node scripts/take_screenshots.js
const { chromium } = require('playwright');
const { spawn, execFileSync } = require('child_process');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'docs', 'screenshots');
const PORT = 5077;
const BASE = `http://127.0.0.1:${PORT}`;
const password = crypto.randomBytes(12).toString('base64url') + 'aA1!';
const inst = fs.mkdtempSync(path.join(os.tmpdir(), 'sdw-shots-'));
const env = { ...process.env, SDW_INSTANCE_DIR: inst, PYTHONPATH: ROOT };

function py(args) { return execFileSync('python3', ['manage.py', ...args], { cwd: ROOT, env, stdio: 'inherit' }); }

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  py(['init-db']);
  py(['demo-seed', '--username', 'demo', '--password', password]);
  const srv = spawn('python3', ['manage.py', 'run', '--port', String(PORT)], { cwd: ROOT, env, stdio: 'ignore' });
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1360, height: 900 }, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  const shot = async (name, full = true) => { await page.screenshot({ path: path.join(OUT, name + '.png'), fullPage: full }); console.log('saved', name); };
  try {
    for (let i = 0; i < 60; i++) { try { const r = await fetch(BASE + '/'); if (r.ok) break; } catch (e) {} await new Promise(r => setTimeout(r, 500)); }
    await page.goto(BASE + '/'); await shot('01_landing');
    await page.goto(BASE + '/login');
    await page.fill('#username', 'demo'); await page.fill('#password', password);
    await Promise.all([page.waitForNavigation(), page.click('form button[type=submit]')]);
    await shot('02_dashboard');
    const href = await page.getAttribute('a[href^="/images/IMG-"]', 'href');
    await page.goto(BASE + href); await shot('03_image_detail');
    await page.click('text=Verify original hash'); await page.waitForLoadState(); await shot('04_integrity_verified');

    await page.goto(BASE + '/scan/new' + (href ? '?image=' + href.split('/').pop() : ''));
    await shot('05_scan_new_general');
    await page.check('input[name=mode][value=CUSTOM]');
    await shot('06_scan_new_custom');
    await page.check('input[name=mode][value=GENERAL]');
    await page.selectOption('#ranks', '4');
    await Promise.all([page.waitForNavigation(), page.click('form[action*="/scan/start"] button[type=submit]')]);
    await shot('07_scan_running', false);
    await page.waitForURL(/\/scan\/[A-Za-z0-9-]+$/, { timeout: 120000 }).catch(() => {});
    try {
      await page.waitForSelector('text=Generate evidence package', { timeout: 180000 });
    } catch (e) {
      console.log('SCAN DID NOT COMPLETE. url =', page.url());
      console.log((await page.innerText('body')).slice(0, 1500));
      await shot('99_debug_scan_state', false);
      throw e;
    }
    await shot('08_scan_results');
    const mhref = await page.getAttribute('a[href^="/match/"]', 'href');
    if (mhref) { await page.goto(BASE + mhref); await shot('09_match_detail'); await page.goBack(); }
    await page.click('text=Generate evidence package'); await page.waitForLoadState(); await shot('10_evidence_consent');
    await page.check('input[name=consent]');
    await Promise.all([page.waitForNavigation(), page.click('form[action*="nccia"] button[type=submit]')]);
    await shot('11_nccia_simulated_handoff');
    await page.goto(BASE + '/audit'); await shot('12_audit_chain');
    await page.click('text=Run tamper demonstration'); await page.waitForLoadState(); await shot('13_audit_tamper_demo');
    await page.goto(BASE + '/system'); await shot('14_system_status');
    await page.goto(BASE + '/benchmarks'); await shot('15_benchmarks');
    if (errors.length) console.log('CONSOLE ERRORS:', errors);
  } finally {
    await browser.close(); srv.kill();
    fs.rmSync(inst, { recursive: true, force: true });
  }
})().catch(e => { console.error(e); process.exit(1); });
