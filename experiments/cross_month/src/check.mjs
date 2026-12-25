import fs from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
const root = resolve(process.argv[2]||'.');
const content = await fs.readFile(resolve(root,'01_纽约网约车预警演示.html'),'utf8');
const data = JSON.parse(content.split('const data=')[1].split(';\nfunction predictTree')[0]);
const engine = content.slice(content.indexOf('function predictTree'),content.indexOf('const el=id=>'));
const predict = new Function(engine+';return forecast')();
const csv = (await fs.readFile(resolve(root,'results/predictions.csv'),'utf8')).trim().split(/\r?\n/);
const keys = csv.shift().split(',');
let maxError=0, alarmChecks=0, errors=0;
const start=performance.now();
for (const line of csv) {
    const values=line.split(',');
    const row=Object.fromEntries(keys.map((name,index)=>[name,values[index]]));
    const result=predict(data,row.zone,Number(row.tick),Number(row.horizon)/30);
    for(const field of ['wait','pickup'])maxError=Math.max(maxError,Math.abs(result[field]-Number(row['pred_'+field])));
    for(const name of ['flow','full','historical','reg']){
        maxError=Math.max(maxError,Math.abs(result.scores[name]-Number(row[name+'_score'])));
        if(Number(result.alarms[name])!==Number(row[name+'_alarm']))errors++;
        alarmChecks++;
    }
}
const elapsed=performance.now()-start;
console.log({rows:csv.length,maxError,alarmChecks,errors,elapsed});
assert.equal(csv.length,9440);
assert.ok(maxError<0.0001);
assert.equal(errors,0);
for (const step of [1,2]){
    const id=Object.keys(data.zones)[0];
    const expected=predict(data,id,1210,step);
    const zone=data.zones[id];
    const short={...zone,history:zone.history.slice(0,expected.issued),actual:undefined,prev:undefined};
    const truncated={...data,zones:{[id]:short}};
    assert.deepEqual(predict(truncated,id,1210,step),expected);
}
if(process.argv.includes('--fast'))process.exit(0);
const {chromium}=await import(process.env.PLAYWRIGHT_ENTRY || 'playwright');
const browser=await chromium.launch({executablePath:process.env.CHROME_BIN || undefined,headless:true});
const issues=[];
try{
 const page=await browser.newPage({viewport:{width:1440,height:960}});
 page.on('pageerror',error=>issues.push(error.message));
 await page.route(/^https?:/,request=>{issues.push(request.request().url());return request.abort()});
 await page.goto(pathToFileURL(resolve(root,'01_纽约网约车预警演示.html')).href);
 await page.waitForFunction(()=>document.querySelector('#wait').textContent!=='',null,{timeout:5000});
 const shot=async label=>page.screenshot({path:resolve(root,'results',label+'.png'),fullPage:true});
 assert.equal(await page.locator('#zone option').count(),20);
 assert.equal(await page.locator('#map path[data-active]').count(),20);
 assert.ok(await page.locator('#outcome').isHidden());
 await shot('预测');
 assert.equal(await page.inputValue('#zone'),'37');
 assert.equal(await page.innerText('#wait'),'7.39');
 await page.click('#reveal');
 assert.match(await page.innerText('#outcome'),/命中 · 异常新发/);
 assert.match(await page.innerText('#outcome'),/流量分类：不报/);
 await shot('开场核验');
 await page.click('#back');await page.click('#reveal');
 assert.match(await page.innerText('#outcome'),/误报/);
 await page.click('#restart');
 assert.ok(await page.locator('#outcome').isHidden());
 for(const step of ['1','2']){
   await page.selectOption('#step',step);
   for(const method of ['flow','full','historical','reg']){
     await page.selectOption('#method',method);
     for(const kind of ['hit','miss','false','split']){
       await page.click('[data-case="'+kind+'"]');
       assert.ok(await page.locator('#outcome').isVisible());
       if(kind!=='split') assert.ok((await page.innerText('#outcome')).includes({hit:'命中',miss:'漏报',false:'误报'}[kind]));
     }
   }
 }
 await page.selectOption('#method','full');
 await page.click('[data-case="hit"]');
 await page.click('#showDay');
 await shot('核验');
 await page.click('#next');assert.ok(await page.locator('#outcome').isHidden());
 assert.ok(await page.locator('#dayView').isHidden());
 await page.selectOption('#day','26');await page.selectOption('#slot','0');
 assert.match(await page.innerText('#status'),/6\/25 23:30/);
 await page.click('#play');await page.waitForFunction(()=>document.querySelector('#slot').value==='1');await page.click('#play');
 await page.click('#zoom');
 await page.locator('#map path[data-active]').first().dispatchEvent('click');
 await page.selectOption('#day','30');await page.selectOption('#slot','43');
 assert.ok(await page.isDisabled('#next'));
 await page.click('[data-tab="study"]');await shot('实验');
 assert.match(await page.innerText('#crossNote'),/命中 \+156/);
 await page.selectOption('#studyStep','1');await shot('近端');
 assert.match(await page.innerText('#crossNote'),/命中 \+255/);
 for(const [budget,count] of [['1','236'],['5','1,180'],['3','708']]){
    await page.selectOption('#budget',budget);
    assert.ok((await page.innerText('#ranking')).replaceAll(',','').includes(count.replace(',','')));
 }
 for(const width of [390,768,1366]){
  await page.setViewportSize({width,height:820});
  for(const name of ['live','study','about']){
   await page.click('[data-tab="'+name+'"]');
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),name+' overflow at '+width);
  }
 }
 await page.setViewportSize({width:1440,height:810});
 await page.reload();
 await page.click('#zoom');
 const folder=resolve(root,'04_投影备用截图');
 await fs.mkdir(folder,{recursive:true});
 const project=async (label,selector)=>{
  await page.mouse.move(1,1);
  const position=await page.locator(selector).boundingBox();
  const top=await page.evaluate(()=>window.scrollY);
  await page.evaluate(value=>window.scrollTo(0,value),Math.max(0,top+position.y+position.height-798));
  const box=await page.locator(selector).boundingBox();
  console.log(label,box.y,box.height);
  await page.screenshot({path:resolve(folder,label+'.png')});
 };
 await page.addStyleTag({content:'#live>.panel,.examples,#study .panel:has(>#errors),#study .panel:has(>#days),footer{display:none!important}'});
 await project('1_发布预测','#reveal');
 await page.addStyleTag({content:'#live>.intro p{display:none}#live .intro{padding:5px 0}#chart{height:115px}'});
 await page.click('#reveal');await project('2_核验新发','#outcome');
 await page.click('#back');await page.click('#reveal');await project('3_核验误报','#outcome');
 await page.click('[data-tab="study"]');
 await project('4_六月对照与九月复验','#transferPanel');
 await page.addStyleTag({content:'#study .stack>.two,#transferPanel{display:none!important}'});
 await project('5_相同名额与误报','#warnings');
 assert.deepEqual(issues,[]);
 await fs.writeFile(resolve(root,'results/verification.json'),JSON.stringify({rows:csv.length,alarmChecks,errors,maxError,elapsedMs:elapsed,issues,cutoffTest:true},null,2));
 console.log('Browser passed');
}finally{console.log(issues);await browser.close()}
