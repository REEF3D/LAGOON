; SPDX-License-Identifier: GPL-3.0-or-later
; Architect: Hans Bihs
; Inno Setup recipe of the LAGOON installer for Windows. build_exe.ps1 runs it with
;   iscc /DAppVersion=<version> /DSourceDir=<the PyInstaller folder>
;        /DIconFile=<LAGOON.ico> /DOutputDir=<dist-win> LAGOON.iss
; It installs for the user alone (no administrator needed) or, chosen in the first
; dialog, for everyone; adds LAGOON to the Start menu and, if asked, the desktop; and
; can be removed under Settings > Apps.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6A1F2C3B-8E4D-4B7A-9C2E-5D3F1A0B7E64}
AppName=LAGOON
AppVersion={#AppVersion}
AppVerName=LAGOON {#AppVersion}
AppPublisher=REEF3D
AppPublisherURL=https://github.com/REEF3D/LAGOON
AppSupportURL=https://reef3d.github.io/LAGOON/
DefaultDirName={autopf}\LAGOON
DefaultGroupName=LAGOON
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile={#SourcePath}\..\..\LICENSE
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\LAGOON.exe
OutputDir={#OutputDir}
OutputBaseFilename=LAGOON-{#AppVersion}-windows-x64-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\LAGOON"; Filename: "{app}\LAGOON.exe"
Name: "{group}\{cm:UninstallProgram,LAGOON}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\LAGOON"; Filename: "{app}\LAGOON.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\LAGOON.exe"; Description: "{cm:LaunchProgram,LAGOON}"; Flags: nowait postinstall skipifsilent
