Plan
- Local FastAPI dashboard: task table with status editing, Run queue, live MJPEG view with mouse camera, verdict and video (PR #55, on #54).
Done
- Dashboard, RunQueue, page; end-to-end OpenDrawer run over HTTP succeeded; pushed d2427865e3.
- Code review (high): 7 of 10 findings fixed, 14 dashboard tests, 51 across the experiment folders; pushed ddd533f5c3.
Next
- User tries the page; merge #53, #54, #55 and #49 into integration when asked.
- Open from review: stopping the dashboard mid-run leaves the record at running; boundary 'frame' spelled twice.
