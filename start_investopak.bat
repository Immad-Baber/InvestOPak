@echo off
REM Double-click: starts InvestOPak (backend on 8000 + Module 2 on 8002).
REM For backend only, run in PowerShell:  .\start_investopak.ps1 -NoModule2
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_investopak.ps1" %*
