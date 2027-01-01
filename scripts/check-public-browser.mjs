import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const { CHATOTL_BROWSER_DIR, CHROME_PATH, CHATOTL_SCREENSHOTS = 'browser-screenshots' } = process.env;
assert.ok(CHATOTL_BROWSER_DIR && CHROME_PATH, 'Set CHATOTL_BROWSER_DIR and CHROME_PATH.');

const require = createRequire(join(CHATOTL_BROWSER_DIR, 'package.json'));
const { chromium } = require('playwright-core');
const origin = 'http://127.0.0.1:3100';
const server = spawn(process.execPath, [
  'node_modules/next/dist/bin/next', 'start', '--hostname', '127.0.0.1', '--port', '3100',
], { stdio: 'inherit' });

async function waitForServer() {
  for (let attempt = 0; attempt < 80; attempt++) {
    assert.equal(server.exitCode, null, 'Next.js stopped before it was ready.');
    const response = await fetch(origin, { signal: AbortSignal.timeout(1000) }).catch(() => null);
    if (response?.ok) return;
    await delay(250);
  }
  assert.fail('Next.js did not become ready.');
}

async function openPage(page, path) {
  const response = await page.goto(origin + path, { waitUntil: 'domcontentloaded' });
  assert.equal(response?.status(), 200, `Expected HTTP 200 for ${path}`);
}

async function checkWidth(page, label) {
  const widths = await page.evaluate(() => ({
    page: document.documentElement.scrollWidth,
    viewport: document.documentElement.clientWidth,
  }));
  assert.ok(widths.page <= widths.viewport, `${label} overflows its viewport: ${JSON.stringify(widths)}`);
}

async function checkBrand(page) {
  const mark = page.getByRole('link', { name: 'ChatOTL home' }).first().locator('img.site-mark');
  await mark.waitFor({ state: 'visible' });
  await mark.evaluate(image => image.decode());
  assert.equal(await mark.getAttribute('src'), '/chatotl-icon-white.webp');
  assert.equal(await mark.evaluate(image => image.naturalWidth), 256);
  // Sample the three actual indicator centers, not a CSS tint or placeholder.
  const dotPixels = await mark.evaluate(image => {
    const canvas = document.createElement('canvas');
    canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(image, 0, 0);
    return [.434, .5, .565].map(x => Array.from(ctx.getImageData(Math.floor(canvas.width * x), Math.floor(canvas.height * .607), 1, 1).data));
  });
  for (const [r, g, b, a] of dotPixels) {
    assert.ok(Math.min(r, g, b) >= 235 && Math.max(r, g, b) - Math.min(r, g, b) <= 14 && a === 255, 'Logo indicator must be white: ' + [r,g,b,a]);
  }
  const touchIcon = await page.evaluate(async () => {
    const image = new Image();
    image.src = '/chatotl-touch-white.png'; await image.decode();
    return [image.naturalWidth, image.naturalHeight];
  });
  assert.deepEqual(touchIcon, [180, 180]);
  assert.equal(await mark.getAttribute('alt'), '');
  assert.ok(await page.locator('link[rel="icon"][href="/chatotl-icon-white.webp"]').count());
  assert.ok(await page.locator('link[rel="apple-touch-icon"][href="/chatotl-touch-white.png"]').count());
}

async function checkHome(page, name) {
  await openPage(page, '/');
  await checkBrand(page);
  await page.getByRole('heading', { level: 1, name: 'Your AI. Your space.' }).waitFor();
  assert.equal(await page.locator('.site-home').evaluate(el => getComputedStyle(el).getPropertyValue('--brand-accent').trim()), '#f4f7fa');
  assert.equal(await page.locator('.site-home-hero img').getAttribute('src'), '/chatotl-icon-white.webp');
  assert.equal(await page.locator('meta[property="og:title"]').getAttribute('content'), 'ChatOTL — Your AI. Your space.');
  assert.match(await page.locator('meta[property="og:description"]').getAttribute('content'), /ongoing in-house language model development\.$/);
  await page.getByText('Ask questions, work with files and build on your conversations in one private AI workspace. Start free.', { exact: true }).waitFor();
  await page.getByText('Independently built, with our own AI technology in development.', { exact: false }).waitFor();
  assert.equal(await page.locator('.site-home-technology a').getAttribute('href'), '/research');
  assert.equal(await page.locator('.site-research-teaser, .site-research-stats, .site-research-models').count(), 0);
  const skip = page.getByRole('link', { name: 'Skip to content' });
  await page.keyboard.press('Tab');
  assert.ok(await skip.evaluate((element) => element === document.activeElement), 'Skip link should receive first focus.');
  const demo = page.locator('details.site-home-demo');
  const toggle = demo.locator('summary');
  assert.equal(await demo.evaluate(element => element.open), false, 'Example is optional by default.');
  assert.equal(await demo.locator('.site-preview').count(), 0, 'Defer the example component until opened.');
  assert.equal(await demo.getByRole('group', { name: 'Example topics' }).isVisible(), false);
  await toggle.focus();
  await page.keyboard.press('Enter');
  assert.equal(await demo.evaluate(element => element.open), true);
  const topics = page.getByRole('group', { name: 'Example topics' });
  const example = page.getByRole('region', { name: 'Explore example conversations' });
  await topics.waitFor();
  for (const [label, question] of [
    ['Learn', 'Explain compound interest like I’m new to it.'],
    ['Work', 'Turn these meeting notes into a follow-up.'],
    ['Create', 'Give me a visual direction for a café poster.'],
    ['Everyday', 'Help me plan a relaxed Saturday with friends.'],
  ]) {
    const button = topics.getByRole('button', { name: label, exact: true });
    await button.focus();
    await page.keyboard.press('Enter');
    await topics.getByRole('button', { name: label, exact: true, pressed: true }).waitFor();
    await example.getByText(question, { exact: true }).waitFor();
    assert.equal(await topics.locator('[aria-pressed="true"]').count(), 1);
    await checkWidth(page, `${name} home (${label})`);
  }
  await page.screenshot({ path: join(CHATOTL_SCREENSHOTS, `home-example-${name}.png`), fullPage: true });
  await toggle.focus();
  await page.keyboard.press('Enter');
  assert.equal(await demo.evaluate(element => element.open), false);
  await checkWidth(page, `${name} collapsed home`);
  await toggle.focus();
  await page.keyboard.press('Enter');
  await topics.getByRole('button', { name: 'Everyday', exact: true, pressed: true }).waitFor();
  await toggle.focus();
  await page.keyboard.press('Enter');
  const primary = page.getByRole('link', { name: 'Start chatting free', exact: true });
  assert.equal(await primary.count(), 1, 'Homepage should have one chat CTA.');
  assert.equal(await primary.getAttribute('href'), '/auth?mode=signup&next=%2Fchat');
  assert.equal(await primary.getAttribute('aria-describedby'), 'home-free-allowance');
  await page.getByText('10 AI messages per month on Free', { exact: true }).waitFor();
  const main = page.getByRole('main');
  assert.equal(await main.locator('h1').count(), 1);
  assert.equal(await main.locator('.site-feature, .site-cta').count(), 0);
  const capabilities = page.getByRole('region', { name: 'What you can do with ChatOTL' });
  assert.doesNotMatch(await capabilities.innerText(), /Search the web|Create images/);
  assert.match(await capabilities.innerText(), /without losing your original chat/);
  await page.getByRole('link', { name: 'Pricing', exact: true }).waitFor();
  await page.getByRole('link', { name: 'Sign in', exact: true }).waitFor();
  await page.getByRole('link', { name: 'Privacy', exact: true }).waitFor();
  await page.getByRole('link', { name: 'Terms', exact: true }).waitFor();
  await page.evaluate(() => window.scrollTo(0, 0));
  const box = await primary.boundingBox();
  assert.ok(box && box.y >= 0 && box.y + box.height <= page.viewportSize().height, 'Primary CTA must be above the fold.');
  assert.ok(box.height >= 44, 'Primary CTA must have a comfortable touch target.');
  if (page.viewportSize().width <= 544) assert.ok(box.width >= page.viewportSize().width - 48, 'CTA should use available mobile width.');
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: join(CHATOTL_SCREENSHOTS, `home-${name}.png`), fullPage: true });
  await primary.click();
  await page.waitForURL(origin + '/auth?mode=signup&next=%2Fchat');
  await page.getByRole('heading', { name: 'Create your workspace', exact: true }).waitFor();
  assert.equal(await page.getByLabel('Password', { exact: true }).getAttribute('autocomplete'), 'new-password');
  const password = page.getByLabel('Password', { exact: true });
  await page.getByText('Use at least 8 characters.', { exact: true }).waitFor();
  await password.fill('fixture-only-password');
  await page.getByRole('button', { name: 'Show password', exact: true }).click();
  assert.equal(await password.getAttribute('type'), 'text');
  assert.equal(await password.inputValue(), 'fixture-only-password');
  await page.getByRole('button', { name: 'Hide password', exact: true }).click();
  assert.equal(await password.getAttribute('type'), 'password');
  await page.getByRole('button', { name: 'Show password', exact: true }).click();
  assert.equal(await page.getByRole('button', { name: 'Resend confirmation email' }).count(), 0);
  await checkWidth(page, `${name} direct signup`);
  await page.getByRole('button', { name: /already have an account/i }).click();
  await page.getByRole('heading', { name: 'Sign in', exact: true }).waitFor();
  assert.equal(await page.getByLabel('Password', { exact: true }).getAttribute('autocomplete'), 'current-password');
  assert.equal(await password.getAttribute('type'), 'password', 'Switching modes masks the password again.');
  await password.fill('');
}

async function checkPricing(page, name) {
  // Never contact live billing. Exercise loading, failure, retry, paused and ready states.
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  let attempt = 0;
  const fixture = async route => {
    assert.equal(route.request().method(), 'GET', 'Pricing tests must not initiate payment.');
    attempt++;
    if (attempt === 1) {
      await gate;
      return route.fulfill({ status: 503, json: { error: 'fixture unavailable' } });
    }
    return route.fulfill({ json: { enabled: attempt >= 3 } });
  };
  await page.route('**/api/billing/checkout', fixture);
  try {
    await openPage(page, '/pricing');
    const plans = page.getByRole('region', { name: 'Available plans' });
    await page.getByText('Checking paid plan availability…', { exact: true }).waitFor();
    assert.equal(await plans.getByRole('button', { name: 'Checking availability…', exact: true }).count(), 2);
    assert.equal(await plans.getByRole('button', { name: 'Checking availability…', exact: true }).first().isDisabled(), true);
    assert.equal(await page.getByText(/Paid upgrades are temporarily paused/).count(), 0);
    release();
    await page.getByText('Could not verify paid plan availability. You can still start with Free.', { exact: true }).waitFor();
    assert.equal(await plans.getByRole('button', { name: 'Availability unverified', exact: true }).first().isDisabled(), true);
    await page.getByRole('button', { name: 'Retry availability check' }).click();
    await page.getByText('Paid upgrades are temporarily paused. You can still start with Free.', { exact: true }).waitFor();
    await plans.getByText('$9.99', { exact: false }).waitFor();
    await plans.getByText('Up to 100,000 AI messages per month', { exact: true }).waitFor();
    await page.getByRole('button', { name: /yearly/i }).click();
    await plans.getByText('$99', { exact: false }).waitFor();
    assert.equal(await plans.getByRole('button', { name: /upgrades temporarily paused/i }).count(), 2);
    assert.equal(await plans.getByRole('button', { name: /upgrades temporarily paused/i }).first().isDisabled(), true);
    await checkWidth(page, `${name} pricing`);
    await page.screenshot({ path: join(CHATOTL_SCREENSHOTS, `pricing-${name}.png`), fullPage: true });
    await page.reload();
    await plans.getByRole('button', { name: 'Choose Pro', exact: true }).and(page.locator('button:enabled')).waitFor();
    assert.equal(await plans.getByRole('button', { name: 'Choose Unlimited', exact: true }).isEnabled(), true);
    assert.equal(attempt, 3);
    await checkWidth(page, `${name} ready pricing`);
  } finally {
    release();
    await page.unroute('**/api/billing/checkout', fixture);
  }
}

async function checkConfirmationRetry(page) {
  // Browser-only fixtures: never send real email or create a production account.
  let attempts = 0;
  const routePattern = 'http://127.0.0.1:3101/auth/v1/**';
  const authFixture = async route => {
    const request = route.request();
    const headers = {
      'access-control-allow-origin': origin,
      'access-control-allow-methods': 'POST, OPTIONS',
      'access-control-allow-headers': request.headers()['access-control-request-headers'] || '*',
    };
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    const path = new URL(request.url()).pathname;
    if (path.endsWith('/signup')) return route.fulfill({ status: 200, headers, json: {
      id: '00000000-0000-4000-8000-000000000001', aud: 'authenticated',
      email: 'confirmation-fixture@example.invalid', role: 'authenticated',
      app_metadata: {}, user_metadata: {}, created_at: '2026-01-01T00:00:00Z',
    } });
    if (path.endsWith('/resend')) {
      attempts++;
      return route.fulfill({ status: attempts === 1 ? 429 : 200, headers,
        json: attempts === 1 ? { code: 'over_email_send_rate_limit', msg: 'Fixture resend rate limit' } : {} });
    }
    return route.fallback();
  };
  await page.route(routePattern, authFixture);
  try {
    await page.getByLabel('Email', { exact: true }).fill('confirmation-fixture@example.invalid');
    await page.getByLabel('Password', { exact: true }).fill('fixture-password-123');
    await page.getByRole('button', { name: 'Create account', exact: true }).click();
    await page.getByText('Check your email to confirm your ChatOTL account.', { exact: true }).waitFor();
    const resend = page.getByRole('button', { name: 'Resend confirmation email', exact: true });
    await resend.click();
    await page.getByRole('alert').waitFor();
    await resend.click();
    await page.getByText(/a new link has been sent/).waitFor();
    assert.equal(attempts, 2, 'Resend must remain available after a recoverable error.');
  } finally {
    await page.unroute(routePattern, authFixture);
  }
}

async function checkPasswordRecovery(page) {
  // Never send a real email. Exercise the rendered form against a disposable
  // Supabase Auth response, including a recoverable provider failure and retry.
  let attempts = 0;
  let recoveryRequest;
  const routePattern = 'http://127.0.0.1:3101/auth/v1/**';
  const authFixture = async route => {
    const request = route.request();
    const headers = {
      'access-control-allow-origin': origin,
      'access-control-allow-methods': 'POST, OPTIONS',
      'access-control-allow-headers': request.headers()['access-control-request-headers'] || '*',
    };
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    const url = new URL(request.url());
    if (url.pathname.endsWith('/recover')) {
      assert.equal(request.method(), 'POST');
      recoveryRequest = { body: request.postDataJSON(), url };
      attempts++;
      return route.fulfill({
        status: attempts === 1 ? 429 : 200,
        headers,
        json: attempts === 1
          ? { code: 'over_email_send_rate_limit', msg: 'Fixture recovery rate limit', message: 'Fixture recovery rate limit' }
          : {},
      });
    }
    return route.fallback();
  };

  await page.route(routePattern, authFixture);
  try {
    const email = 'recovery-fixture@example.invalid';
    const field = page.getByRole('textbox', { name: 'Email address' });
    const submit = page.getByRole('button', { name: 'Send reset link', exact: true });
    await field.fill(email);
    await submit.click();
    await page.getByRole('alert').getByText('Fixture recovery rate limit', { exact: true }).waitFor();
    assert.equal(await field.inputValue(), email, 'A failed request must retain the address for retry.');
    await submit.waitFor({ state: 'visible' });
    assert.equal(await submit.isEnabled(), true, 'The form must become usable after a failed request.');

    await submit.click();
    await page.getByRole('status').getByText(
      'If an account matches that email, a ChatOTL password-reset link will arrive shortly. Check your inbox and spam folder.',
      { exact: true },
    ).waitFor();
    assert.equal(attempts, 2, 'The recovery form must allow a retry after a provider failure.');
    assert.equal(recoveryRequest.body.email, email);
    const redirect = recoveryRequest.url.searchParams.get('redirect_to');
    assert.ok(redirect, 'The recovery request must carry a callback redirect.');
    const callback = new URL(redirect);
    assert.equal(callback.origin, origin);
    assert.equal(callback.pathname, '/auth/callback');
    assert.equal(callback.searchParams.get('next'), '/auth/reset-password');
  } finally {
    await page.unroute(routePattern, authFixture);
  }
}

async function checkCallbackRecovery(page) {
  await openPage(page, '/auth?mode=signup&error_code=otp_expired#error=access_denied&error_description=Fixture%20expired');
  await page.getByRole('heading', { name: 'Sign in', exact: true }).waitFor({ timeout: 8000 });
  await page.getByRole('alert').getByText('Fixture expired', { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Resend confirmation email' }).waitFor();
  assert.equal(new URL(page.url()).hash, '');
  assert.equal(await page.getByLabel('Email', { exact: true }).getAttribute('inputmode'), 'email');
}

async function checkAccount(page, name) {
  await openPage(page, '/auth');
  await checkBrand(page);
  await page.getByRole('heading', { name: 'Sign in', exact: true }).waitFor();
  await page.getByLabel('Email', { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Continue with Google' }).waitFor();
  await checkWidth(page, `${name} sign-in`);
  await page.screenshot({ path: join(CHATOTL_SCREENSHOTS, `sign-in-${name}.png`), fullPage: true });
  await page.getByRole('button', { name: /create one/i }).click();
  await page.getByRole('heading', { name: 'Create your workspace' }).waitFor();
  await checkWidth(page, `${name} sign-up`);
  await checkConfirmationRetry(page);
  await page.getByRole('button', { name: /already have an account/i }).click();
  await page.getByRole('link', { name: 'Forgot password?' }).click();
  await page.waitForURL(origin + '/auth/forgot-password');
  await page.getByRole('textbox', { name: 'Email address' }).waitFor();
  await checkPasswordRecovery(page);
  await checkWidth(page, `${name} password recovery`);
}

let browser;
try {
  await mkdir(CHATOTL_SCREENSHOTS, { recursive: true });
  await waitForServer();
  browser = await chromium.launch({ executablePath: CHROME_PATH, headless: true });
  for (const [name, viewport] of Object.entries({
    desktop: { width: 1440, height: 900 },
    mobile: { width: 320, height: 720 },
    landscape: { width: 844, height: 390 },
  })) {
    const page = await browser.newPage({ viewport });
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    const authRequests = [];
    const recordAuth = request => {
      if (request.url().includes('/auth/v1/')) authRequests.push(request.url());
    };
    page.on('request', recordAuth);
    const start = performance.now();
    await openPage(page, '/auth?mode=signup&utm_source=kickstarter&next=%2Fchat');
    await page.getByRole('heading', { name: 'Create your workspace', exact: true }).waitFor();
    await page.getByLabel('Email', { exact: true }).waitFor();
    assert.equal(authRequests.length, 0, 'Cookie-free signup must not request remote auth validation.');
    console.log(`Anonymous signup (${name}): ${Math.round(performance.now() - start)} ms, ${authRequests.length} auth requests.`);
    page.off('request', recordAuth);
    await checkHome(page, name);
    await openPage(page, '/research');
    await page.getByRole('heading', { level: 1, name: 'Technology and research' }).waitFor();
    assert.match(await page.locator('.site-research-disclosure').innerText(), /currently use DeepSeek/);
    assert.equal(await page.getByRole('article').count(), 4);
    assert.equal(await page.getByRole('contentinfo').getByRole('link', { name: 'Technology', exact: true }).getAttribute('href'), '/research');
    await checkWidth(page, name + ' research');
    await page.screenshot({ path: join(CHATOTL_SCREENSHOTS, 'research-' + name + '.png'), fullPage: true });
    await checkPricing(page, name);
    await checkAccount(page, name);
    await checkCallbackRecovery(page);
    assert.deepEqual(errors, [], `Browser errors on ${name}`);
    console.log(`Passed: ${name} homepage examples, pricing, sign-in and recovery, and horizontal overflow checks.`);
    await page.close();
  }
} finally {
  try {
    await browser?.close();
  } finally {
    server.kill();
  }
}
