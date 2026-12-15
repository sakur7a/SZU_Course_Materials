"""Headless acceptance on this local demo only; screenshots stay in the classroom work area."""
import json,sys
from pathlib import Path
from playwright.sync_api import sync_playwright
D=Path(__file__).resolve().parent
out=D/"proof";out.mkdir(exist_ok=True)
def check_ls(browser):
    account=json.loads((D.parents[1]/'migration_audit/local_runtime/private/credentials.json').read_bytes())
    local="http://127.0.0.1:18191"
    page=browser.new_page(viewport=dict(width=1350,height=904))
    page.goto(local+"/user/login/",wait_until="domcontentloaded")
    assert page.url.startswith(local+'/')
    page.locator('input[name=email]').fill(account["username"])
    page.locator('input[name=password]').fill(account["password"])
    page.locator('input[name=password]').press("Enter")
    page.wait_for_url(lambda s: "login" not in s,timeout=15000)
    meta=json.loads((D/"ls_replay/r1-feedback/receipt.json").read_bytes())
    page.goto(local+f"/projects/{meta['project']}/data?task={meta['new_events'][0]['task']}",wait_until="domcontentloaded")
    page.locator('canvas').last.wait_for(state="attached",timeout=30000)
    page.wait_for_timeout(4000)
    page.screenshot(path=str(out/'labelstudio.png'))
    print("Canvas layers:",page.locator('canvas').count())
    page.close()
def check_app(browser,live):
    for w,h in [(1366,875),(390,844)]:
        page=browser.new_page(viewport=dict(width=w,height=h))
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.goto('http://127.0.0.1:18320/',wait_until='networkidle')
        page.get_by_text("HME100K 合成候选页",exact=True).wait_for()
        if live:
            if 'numbers' in sys.argv:
                page.locator('#numbers').click()
                page.get_by_text('数字作业 · 合成候选页',exact=True).wait_for()
            page.locator('#run').click()
            page.locator('.result').first.wait_for(timeout=150000)
            if 'numbers' in sys.argv:
                page.locator('.result').filter(has_text='10-1-251=35').first.click()
                page.locator('#text').fill('10-(-25)=35')
            else:page.locator('.result').first.click()
            page.get_by_text("有误",exact=True).click()
            page.get_by_text('文字错误',exact=True).click()
            assert page.locator('#send').is_enabled()
            assert page.locator('.box').count()==page.locator('.result').count()
            assert page.locator('.box.active').count()==1
            page.locator('#show').uncheck()
            assert not page.locator('#overlay').is_visible()
            page.locator('#show').check()
        page.evaluate("scrollTo(0,0)")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(out/(('numbers' if 'numbers' in sys.argv else ('live' if live else 'ready'))+str(w)+'.png')),full_page=True)
        print(w,page.locator('#status').inner_text(),page.locator('.result').count(),errors)
        assert not errors
        page.close()
if __name__=="__main__":
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,executable_path=str(next((Path.home()/"AppData/Local/ms-playwright/chromium_headless_shell-1243").rglob("chrome-headless-shell.exe"))))
        if 'ls' in sys.argv:check_ls(browser)
        if 'ui' in sys.argv:check_app(browser,'live' in sys.argv)
        browser.close()

