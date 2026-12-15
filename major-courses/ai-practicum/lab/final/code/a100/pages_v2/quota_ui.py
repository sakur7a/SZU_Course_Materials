"""Use a local Chromium test to check the page overlay and the corrected reading in the R3 release."""
from pathlib import Path
from playwright.sync_api import sync_playwright
P=Path(__file__).resolve().parent
with sync_playwright() as pw:
    exe=next((Path.home()/'AppData/Local/ms-playwright/chromium_headless_shell-1243').rglob('chrome-headless-shell.exe'))
    app=pw.chromium.launch(executable_path=str(exe),headless=True)
    for w,h in [(1366,875),(390,844)]:
        page=app.new_page(viewport={'width':w,'height':h})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto('http://127.0.0.1:18320/',wait_until='networkidle')
        page.locator('#numbers').click()
        page.get_by_text("数字作业 · 合成候选页",exact=True).wait_for()
        page.locator('#run').click()
        page.locator('.result').filter(has_text='10-(-25)=35').first.click(timeout=120000)
        assert page.locator('#status').inner_text()=='r3-quota'
        assert page.locator('.result').count()==page.locator('.box').count()==9
        assert page.locator('.box.active').count()==1
        page.locator('summary').click()
        assert page.locator('#versions').input_value()=='r3-quota'
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.evaluate("scrollTo(0,0)")
        page.screenshot(path=str(P/'proof'/f'quota{w}.png'),full_page=True)
        print(w,page.locator('#status').inner_text(),page.locator('.result').count(),errors)
        assert not errors
        page.close()
    app.close()
