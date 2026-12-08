"""Copy verified deliverables after recorded visual review; preserve replaced files and old outputs."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('course_experiment')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    run = Path(args.run).resolve()
    course = Path(args.course_experiment).resolve()
    candidate = run/'report_candidate'
    docx = candidate/'实验报告_2023150001_李文俊.docx'
    html = candidate/'说明文档.html'
    verification = json.loads((run/'metrics/verification.json').read_text())
    assert verification['passed'] and verification['models'] == 16 and verification['prediction_rows'] == 4928
    content = json.loads((run/'metrics/report_content_verification.json').read_text())
    web = json.loads((candidate/'html_qa/html_verification.json').read_text())
    visual = json.loads((run/'metrics/report_visual_verification.json').read_text())
    for result in [content, web, visual]:
        assert result['passed'] and result['docx_sha256'] == digest(docx)
    pages = sorted((candidate/'rendered').glob('page-*.png'))
    assert pages and visual['page_images_sha256'] == {p.name: digest(p) for p in pages}
    assert visual['html_sha256'] == digest(html)
    assert visual['all_docx_pages_reviewed'] and visual['all_html_screenshots_reviewed']
    # 正式 Word 报告按课程原始模板填写（report_template/）；网页版说明文档仍由同一生成器内容导出。
    word = run/'report_template'/'实验报告_2023150001_李文俊.docx'
    word_pages = len(pages)
    if word.exists():
        tv = json.loads((run/'metrics/report_template_verification.json').read_text())
        tvis = json.loads((run/'metrics/report_template_visual_verification.json').read_text())
        assert tv['passed'] and tv['report_sha256'] == digest(word), 'Template-fill verification missing or stale'
        rendered = sorted((run/'report_template'/'rendered').glob('page-*.png'))
        assert tvis['passed'] and tvis['docx_sha256'] == digest(word) and tvis['all_docx_pages_reviewed']
        assert tvis['page_images_sha256'] == {p.name: digest(p) for p in rendered}
        word_pages = tvis['word_page_count']
    else:
        word = docx
    baseline = json.loads((run/'delivery_expected_targets.json').read_text())['targets']
    changed = [name for name, old in baseline.items()
               if (digest(Path(name)) if Path(name).exists() else None) != old]
    assert not changed, ('Delivery targets changed since review started; inspect before replacing', changed)

    stamp = datetime.datetime.now().astimezone().strftime('%Y%m%dT%H%M%S')
    backup = root/'archives'/('lab-delivery-before-'+stamp)
    copied = {}

    def copy(source, destination, backup_relative):
        if destination.exists() and digest(destination) != digest(source):
            saved = backup/backup_relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination, saved)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        assert digest(destination) == digest(source)
        copied[str(destination)] = digest(destination)

    for source, name in [(word, '实验报告_2023150001_李文俊.docx'), (html, '说明文档.html')]:
        copy(source, root/'report'/name, Path('repo-report')/name)
    for source, name in [(word, '对话问答回避检测与跨场景迁移分析_2023150001_李文俊.docx'),
                         (html, '说明文档_对话问答回避检测与跨场景迁移分析.html')]:
        copy(source, course/'实验报告'/name, Path('course-report')/name)
    code = course/'code'
    source_files = []
    for folder in ['src', 'tools', 'docs', 'report']:
        source_files.extend(p for p in (root/folder).rglob('*')
                            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    source_files.extend(root/n for n in ['README.md', 'requirements.txt', 'setup.sh', 'run_all.sh', 'verify_repro.sh', '.gitignore'])
    for p in source_files:
        relative = p.relative_to(root)
        copy(p, code/relative, Path('course-code')/relative)
    for p in run.rglob('*'):
        relative = p.relative_to(run)
        if not p.is_file() or relative == Path('delivery_manifest.json') or {'report_candidate', 'report_template'} & set(relative.parts) or p.suffix in ['.pt', '.npy', '.lock', '.tmp']:
            continue
        destination = code/'runs'/run.name/relative
        # The new run is copied alongside historical outputs; no files are removed.
        copy(p, destination, Path('course-code/runs')/run.name/relative)
    # The formal from-scratch reproduction cited in the report travels with the code (weights and embedding caches excluded).
    reproduction = None
    record = run/'final_audit/reproduction.json'
    if record.exists():
        rp = json.loads(record.read_text())
        assert rp['passed'], 'Reproduction comparison did not pass'
        rep = (root/rp['output_dir']).resolve()
        evidence = list(rep.rglob('*')) + list(rep.parent.glob(rep.name+'.prep/*'))
        evidence += [rep.parent/(rep.name+suffix) for suffix in ['.exit', '.console.log', '.launch.json']]
        for p in evidence:
            if not p.is_file() or p.suffix in ['.pt', '.npy', '.lock', '.tmp']:
                continue
            relative = p.relative_to(rep.parent)
            copy(p, code/'runs'/relative, Path('course-code/runs')/relative)
        reproduction = str(rep.relative_to(root))
    manifest = dict(delivered_at=datetime.datetime.now().astimezone().isoformat(),
                    docx_sha256=digest(word), html_sha256=digest(html), html_source_docx_sha256=digest(docx),
                    page_count=word_pages, backup_directory=str(backup),
                    reproduction_run=reproduction, files=copied, cloud_delivery_verified=False, course_platform_submitted=False)
    (run/'delivery_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    shutil.copy2(run/'delivery_manifest.json', code/'runs'/run.name/'delivery_manifest.json')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
