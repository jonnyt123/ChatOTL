import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
const origin='http://127.0.0.1:3100';
function isExpectedWebKitPrefetchCancellation(message) {
  const suffix = ' due to access control checks.';
  if (!message.endsWith(suffix)) return false;
  const requestPath = message.slice(0, -suffix.length).replace(/^\\//, '');
  try {
    const cancelled = new URL('http://' + requestPath);
    return cancelled.origin === origin && cancelled.searchParams.has('_rsc');
  } catch {
    return false;
  }
}
const require=createRequire(join(process.env.CHATOTL_BROWSER_DIR,'package.json'));
const {webkit,devices}=require('playwright');
const server=spawn(process.execPath,['node_modules/next/dist/bin/next','start','--hostname','127.0.0.1','--port','3100'],{stdio:'inherit'});
let browser;
try {
  for(let attempt=0;attempt<80;attempt++){
    if((await fetch(origin).catch(()=>null))?.ok)break;
    if(attempt===79)assert.fail('server not ready');
    await delay(250);
  }
  browser=await webkit.launch();
  for(const [name,viewport] of [['portrait',{width:390,height:844}],['landscape',{width:844,height:390}],['small',{width:320,height:720}]]){
    const context=await browser.newContext({...devices['iPhone 13'],viewport,screen:viewport});
    const page=await context.newPage();
    const errors=[];
    page.on('pageerror',e=>{
      // WebKit can report same-origin RSC prefetches cancelled while their
      // document is being replaced as access-control page errors. These are
      // browser lifecycle cancellations, not CORS or application failures.
      // Keep all other page errors fatal.
      if (!isExpectedWebKitPrefetchCancellation(e.message)) errors.push(e.message);
    });
    const width=async()=>assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=document.documentElement.clientWidth),'horizontal overflow: '+name);
    await page.goto(origin);
    await page.getByRole('heading',{level:1,name:'Your AI. Your space.'}).waitFor();
    assert.equal(await page.locator('.site-home-hero img').getAttribute('src'), '/chatotl-icon-white.webp');
    const mark = page.getByRole('link', { name: 'ChatOTL home' }).first().locator('img.site-mark');
    await mark.waitFor({state:'visible'});
    await mark.evaluate(img => img.decode());
    const accent = await page.locator('.site-home').evaluate(el => getComputedStyle(el).getPropertyValue('--brand-accent').trim());
    assert.equal(accent, '#f4f7fa');
    await width();
    const demo=page.locator('details.site-home-demo');
    await demo.locator('summary').tap();
    await page.getByRole('group',{name:'Example topics'}).waitFor();
    await page.getByRole('button',{name:'Work',exact:true}).tap();
    await page.getByText('Turn these meeting notes into a follow-up.',{exact:true}).waitFor();
    await width();
    await demo.locator('summary').tap();
    await page.getByRole('link',{name:'Start chatting free',exact:true}).tap();
    await page.getByRole('heading',{name:'Create your workspace',exact:true}).waitFor();
    await page.getByLabel('Password',{exact:true}).fill('fixture-only-password');
    await page.getByRole('button',{name:'Show password',exact:true}).tap();
    assert.equal(await page.getByLabel('Password',{exact:true}).getAttribute('type'),'text');
    await page.getByRole('button',{name:'Hide password',exact:true}).tap();
    assert.equal(await page.getByLabel('Password',{exact:true}).getAttribute('type'),'password');
    await width();
    let pricingAttempts=0;
    await page.route('**/api/billing/checkout',route=>{
      assert.equal(route.request().method(),'GET');
      pricingAttempts++;
      return pricingAttempts===1 ? route.fulfill({status:503,json:{}}) : route.fulfill({json:{enabled:true}});
    });
    await page.goto(origin+'/research');
    await page.getByRole('heading',{level:1,name:'Technology and research'}).waitFor();
    await width();
    assert.match(await page.locator('.site-research-disclosure').innerText(),/currently use DeepSeek/);
    await page.goto(origin+'/pricing');
    const plans=page.getByRole('region',{name:'Available plans'});
    await plans.getByRole('button',{name:'Availability unverified',exact:true}).first().waitFor();
    const retry=page.getByRole('button',{name:'Retry availability check'});
    const retryBox=await retry.boundingBox();
    assert.ok(retryBox&&retryBox.height>=44);
    await retry.tap();
    await plans.getByRole('button',{name:'Choose Pro',exact:true}).and(page.locator('button:enabled')).waitFor();
    assert.equal(pricingAttempts,2);
    await width();
    assert.deepEqual(errors,[]);
    console.log('WebKit mobile touch profile passed: '+name);
    await context.close();
  }
} finally {try{await browser?.close()}finally{server.kill()}}
