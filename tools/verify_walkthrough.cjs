// Check the self-contained report page without using a signed-in browser session.
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const {pathToFileURL} = require('url');
const {chromium} = require(process.env.NLP_PLAYWRIGHT_PATH || '/Users/wenjun/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');

(async () => {
  const [html, docx, output] = process.argv.slice(2).map(p => path.resolve(p));
  if (!html || !docx || !output) throw Error('Usage: node verify_walkthrough.cjs HTML DOCX QA_DIRECTORY');
  fs.mkdirSync(output, {recursive: true});
  const expectedHash = crypto.createHash('sha256').update(fs.readFileSync(docx)).digest('hex');
  const browser = await chromium.launch({headless: true,
    executablePath: process.env.NLP_CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    args: ['--disable-gpu', '--disable-background-networking']});
  const checks = [];
  try {
    for (const [name, width, height] of [['desktop', 1440, 1100], ['mobile', 390, 844]]) {
      const page = await browser.newPage({viewport: {width, height}});
      await page.route(/^https?:/, route => route.abort());
      await page.goto(pathToFileURL(html).href);
      // Decode all embedded images, including images below the lazy-load threshold.
      await page.locator('img').evaluateAll(async images => {
        await Promise.all(images.map(async image => {
          image.loading = 'eager';
          await image.decode();
        }));
      });
      const result = await page.evaluate(() => ({
        sourceHash: document.querySelector('meta[name="source-docx-sha256"]')?.content,
        headings: document.querySelectorAll('article h2').length,
        images: document.images.length,
        brokenImages: [...document.images].filter(i => !i.complete || !i.naturalWidth).length,
        missingAnchors: [...document.querySelectorAll('aside a')].map(a => a.hash.slice(1))
          .filter(id => !document.getElementById(id)),
        horizontalOverflow: document.documentElement.scrollWidth > innerWidth + 1,
        bodyText: document.querySelector('article')?.innerText || ''
      }));
      if (result.sourceHash !== expectedHash || result.headings < 8 || result.images < 10 ||
          result.brokenImages || result.missingAnchors.length || result.horizontalOverflow ||
          !result.bodyText.includes('实验结论')) {
        delete result.bodyText;
        throw Error(name + ': ' + JSON.stringify(result));
      }
      delete result.bodyText;
      checks.push({viewport: name, ...result});
      await page.screenshot({path: path.join(output, name + '-opening.png')});
      for (const [label, text] of [['cases', '逐条复核的典型误判'], ['evidence', '结果核验与复现材料']]) {
        await page.getByRole('heading', {name: text, exact: false})
          .evaluate(el => el.scrollIntoView({block: 'start', behavior: 'instant'}));
        await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
        await page.screenshot({path: path.join(output, name + '-' + label + '.png')});
      }
      await page.close();
    }
  } finally { await browser.close(); }
  const result = {passed: true, docx_sha256: expectedHash, checks, visual_review_required: true};
  fs.writeFileSync(path.join(output, 'html_verification.json'), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result, null, 2));
})().catch(error => {console.error(error); process.exitCode = 1;});
