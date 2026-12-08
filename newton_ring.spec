# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for Newton's Ring AI Platform
==============================================
Builds server.py into a standalone executable.
Static files (HTML/JS/CSS) and data (models, samples) are copied separately.

Usage:
  pyinstaller newton_ring.spec
"""

import os
import sys

# Use current working directory (build.bat ensures we're in the right place)
PROJECT_DIR = os.getcwd()

block_cipher = None

a = Analysis(
    [os.path.join(PROJECT_DIR, 'server.py')],
    pathex=[PROJECT_DIR],
    binaries=[],
    datas=[],  # Data files copied separately by build script
    hiddenimports=[
        # uvicorn internals
        'uvicorn.logging',
        'uvicorn.loops',
        'uvicorn.loops.auto',
        'uvicorn.loops.asyncio',
        'uvicorn.protocols',
        'uvicorn.protocols.http',
        'uvicorn.protocols.http.auto',
        'uvicorn.protocols.http.h11_impl',
        'uvicorn.protocols.http.httptools_impl',
        'uvicorn.protocols.websockets',
        'uvicorn.protocols.websockets.auto',
        'uvicorn.protocols.websockets.wsproto_impl',
        'uvicorn.protocols.websockets.websockets_impl',
        'uvicorn.lifespan',
        'uvicorn.lifespan.on',
        # fastapi
        'fastapi',
        'fastapi.middleware',
        'fastapi.middleware.cors',
        'fastapi.staticfiles',
        'fastapi.responses',
        # pydantic
        'pydantic',
        'pydantic.fields',
        # starlette
        'starlette',
        'starlette.middleware',
        'starlette.routing',
        'starlette.responses',
        'starlette.staticfiles',
        # numpy / cv2
        'numpy',
        'cv2',
        'cv2.data',
        # PIL
        'PIL',
        'PIL.Image',
        # email validators (used by pydantic)
        'email_validator',
        # anyio (used by starlette)
        'anyio',
        'anyio._backends',
        'anyio._backends._asyncio',
        # h11 (used by uvicorn)
        'h11',
        # httptools
        'httptools',
        # websockets
        'websockets',
        'websockets.legacy',
        'websockets.legacy.server',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'matplotlib', 'scipy', 'pandas', 'tkinter', 'IPython',
        'jupyter', 'notebook', 'pytest', 'setuptools', 'pip',
        'distutils', 'unittest', 'xmlrpc', 'ftplib', 'imaplib',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,  # --onedir mode
    name='NewtonRingServer',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,  # Keep console window for debugging
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='NewtonRing',
)
