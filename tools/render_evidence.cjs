// Capture a local viewer of actual result files; this is not a terminal image.
const fs=require('fs'),path=require('path');
const {chromium}=require(process.env.NLP_PLAYWRIGHT_PATH||'/Users/wenjun/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const run=path.resolve(process.argv[2]);
const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
(async()=>{
 const source=fs.readFileSync(path.join(run,'evidence_summary.txt'),'utf8');
 const split=source.indexOf('\nModel');if(split<0)throw Error('Missing model output');
 const footer=`<footer>原始文件：${escape(run)}/evidence_summary.txt<br>生成命令：.venv/bin/python tools/evidence_summary.py ${escape(path.relative(process.cwd(),run))}<br>本页面用于查看保存的运行结果，不是交互式终端。</footer>`;
 const card=(id,title,text)=>`<article id="${id}"><h1>${title}</h1><p>本机实际运行文件的查看页</p><pre>${escape(text.trim())}</pre>${footer}</article>`;
 const html=`<!doctype html><meta charset="utf-8"><title>NLP 实验运行文件核验</title><style>*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#202936;font-family:Arial,"PingFang SC",sans-serif;padding:26px}article{background:white;border:1px solid #d6dce3;border-radius:12px;padding:28px;margin-bottom:28px}h1{font-size:30px;margin:0 0 12px}p{font-size:21px;color:#556171;margin:0 0 20px}pre{background:#202934;color:#e9f0f6;border-radius:8px;padding:24px;font:23px/1.6 Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere}footer{font-size:18px;line-height:1.7;color:#556171;overflow-wrap:anywhere}</style>${card('data','数据读取、字段映射与固定划分',source.slice(0,split))}${card('results','模型指标与预测文件核验',source.slice(split))}`;
 const file=path.join(run,'evidence_view.html');fs.writeFileSync(file,html);
 const browser=await chromium.launch({headless:true,executablePath:process.env.NLP_CHROME_PATH||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',args:['--disable-gpu','--disable-background-networking']});
 try{
  const page=await browser.newPage({viewport:{width:1200,height:1000},deviceScaleFactor:1.5});
  await page.route(/^https?:/,route=>route.abort());await page.goto('file://'+file);
  for(const [id,name] of [['data','evidence_data'],['results','evidence_results']])await page.locator('#'+id).screenshot({path:path.join(run,'figures',name+'.png')});
  await page.screenshot({path:path.join(run,'figures/evidence_view.png'),fullPage:true});
  console.log('Saved two readable screenshots of actual result-file output:',run);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
