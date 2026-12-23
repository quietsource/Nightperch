; Nightperch installer — built with Inno Setup (installed under .tools\innosetup)
#define AppName "Nightperch"
#define AppVersion "0.2.0"

[Setup]
AppId={{6F1D7C1E-5B7A-4C57-9C0E-C7A9A1E3C7F1}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=quietsource
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
SetupIconFile=..\assets\nightperch.ico
OutputBaseFilename=Nightperch-Setup-{#AppVersion}
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\Nightperch.exe
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern dark
DisableProgramGroupPage=yes
; same AppId as the Cypher releases, so this replaces them, but in its own folder
UsePreviousAppDir=no
UsePreviousGroup=no
CloseApplications=yes
AppMutex=NightperchRunning
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[InstallDelete]
; the search bundle is replaced whole, so nothing from an older one is left to be loaded
Type: filesandordirs; Name: "{app}\search"
; what the app left behind under its old name (its data is elsewhere and is carried over by the app)
Type: filesandordirs; Name: "{localappdata}\Programs\Cypher"
Type: files; Name: "{autoprograms}\Cypher.lnk"
Type: files; Name: "{autodesktop}\Cypher.lnk"

[Files]
Source: "..\.tools\target\release\nightperch.exe"; DestDir: "{app}"; DestName: "Nightperch.exe"; Flags: ignoreversion
Source: "..\Prompt.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\search\*"; DestDir: "{app}\search"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\dist\engine\*"; DestDir: "{app}\engine"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\Nightperch.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\Nightperch.exe"; Tasks: desktopicon

[Run]
; Started through Explorer on purpose: a program launched by Setup itself inherits Setup's RedirectionGuard,
; and then neither Nightperch nor anything it runs can follow the folder links tools such as uvx rely on.
Filename: "{win}\explorer.exe"; Parameters: """{app}\Nightperch.exe"""; Description: "Launch Nightperch"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Models, chats and the runtime live in %LOCALAPPDATA%\Nightperch and are intentionally kept.
Type: filesandordirs; Name: "{app}"
