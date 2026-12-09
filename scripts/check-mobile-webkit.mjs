import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
const origin='http://127.0.0.1:3100';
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
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const width=async()=>assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=document.documentElement.clientWidth),'horizontal overflow: '+name);
    await page.goto(origin);
    await page.getByRole('heading',{level:1,name:'Your AI. Your space.'}).waitFor();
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
    await page.goto(origin+'/pricing');
    await page.getByRole('region',{name:'Available plans'}).waitFor();
    await width();
    assert.deepEqual(errors,[]);
    console.log('WebKit mobile touch profile passed: '+name);
    await context.close();
  }
} finally {try{await browser?.close()}finally{server.kill()}}
