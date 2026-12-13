// Browser check: load the site, add the sample documents, ask three questions (answer, injection, refusal),
// fail on console errors, and save screenshots at 375, 768 and 1280 px.
//   BASE=http://localhost:8110 OUT=docs/screenshots node e2e/shots.mjs
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';

const BASE = process.env.BASE || 'http://localhost:8110/';
const OUT = process.env.OUT || 'docs/screenshots';
const TAG = process.env.TAG || 'live';
mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch();
const errors = [];
for (const [name, width] of [['mobile', 375], ['tablet', 768], ['desktop', 1280]]) {
  const page = await browser.newPage({ viewport: { width, height: 900 } });
  page.on('console', m => { if (m.type() === 'error' && !(TAG === 'static' && m.text().includes('404'))) errors.push(`${name}: ${m.text()}`); });
  page.on('pageerror', e => errors.push(`${name}: ${e.message}`));
  await page.goto(BASE);
  await page.getByRole('button', { name: 'Load sample documents' }).click();
  await page.locator('.docs li .doc-title').first().waitFor();
  for (const [q, expect] of [['When does the reading room open?', '.badge-warn'], ['What is the GDP of Japan?', '.refusal'], ['Who led the Normans at Hastings?', '.cite']]) {
    await page.fill('#ws-q', q);
    await page.getByRole('button', { name: 'Ask', exact: true }).click();
    await page.locator(`.answer-box ${expect}`).first().waitFor({ timeout: 30000 });
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  if (await page.getByText('nullnull').count()) errors.push(`${name}: stray null text`);
  await page.screenshot({ path: `${OUT}/${TAG}-${name}.png`, fullPage: width >= 1000 });
  if (name === 'desktop') {
    await page.getByRole('tab', { name: 'Retrieval' }).click();
    await page.waitForTimeout(300);
    await page.screenshot({ path: `${OUT}/${TAG}-retrieval.png` });
  }
  await page.close();
}
await browser.close();
if (errors.length) { console.error(errors.join('\n')); process.exit(1); }
console.log('ok: no console errors');
