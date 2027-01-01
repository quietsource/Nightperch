; Nightperch installer — built with Inno Setup (installed under .tools\innosetup)
#define AppName "Nightperch"
#define AppVersion "0.6.2"

[Setup]
AppId={{6F1D7C1E-5B7A-4C57-9C0E-C7A9A1E3C7F1}
AppName={#AppName}
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}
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
; upgrading is the normal case and gets a note instead of a warning (see [Code], which still asks
; about a folder holding something else)
DirExistsWarning=no
DisableDirPage=no
; same AppId as the Cypher releases, so this replaces them, but in its own folder
UsePreviousAppDir=no
UsePreviousGroup=no
CloseApplications=yes
#ifndef PagePreview
AppMutex=NightperchRunning
#endif
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Registry]
; "Start with Windows" is set from inside the app; uninstalling takes the entry away with it
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: none; ValueName: "Nightperch"; Flags: uninsdeletevalue dontcreatekey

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
; an update started from inside the app opens the new version by itself
Filename: "{win}\explorer.exe"; Parameters: """{app}\Nightperch.exe"""; Flags: nowait; Check: IsUpdate

[UninstallDelete]
; Models, chats and the runtime live in %LOCALAPPDATA%\Nightperch and are intentionally kept.
Type: filesandordirs; Name: "{app}"

[Code]
var
  UpgradeNote: TNewStaticText;

function IsUpdate: Boolean;
begin
  Result := ExpandConstant('{param:UPDATE|0}') = '1';
end;

{ The app starts an update and then closes itself: give it time to, before asking anyone. }
function InitializeSetup: Boolean;
var
  Waited: Integer;
begin
  Waited := 0;
  while IsUpdate and CheckForMutexes('NightperchRunning') and (Waited < 150) do begin
    Sleep(200);
    Waited := Waited + 1;
  end;
  Result := True;
end;

function IsInstalledIn(Dir: String): Boolean;
begin
  Result := FileExists(AddBackslash(Dir) + 'Nightperch.exe');
end;

{ What the note says about the chosen folder; empty for a fresh install. }
function NoteFor(Dir: String): String;
var
  Have: String;
begin
  Result := '';
  if not IsInstalledIn(Dir) then exit;
  if not GetVersionNumbersString(AddBackslash(Dir) + 'Nightperch.exe', Have) then Have := '';
  if Have = '{#AppVersion}.0' then
    Result := 'Nightperch {#AppVersion} is already here. Setup will reinstall it.'
  else begin
    if (Length(Have) > 2) and (Copy(Have, Length(Have) - 1, 2) = '.0') then Delete(Have, Length(Have) - 1, 2);
    Result := Trim('Nightperch ' + Have) + ' is already here. Setup will upgrade it to {#AppVersion}.';
  end;
  Result := Result + ' Your chats, models and settings stay.';
end;

procedure DirChanged(Sender: TObject);
begin
  UpgradeNote.Caption := NoteFor(WizardDirValue);
end;

procedure InitializeWizard;
var
  Before: String;
begin
  UpgradeNote := TNewStaticText.Create(WizardForm);
  UpgradeNote.Parent := WizardForm.SelectDirPage;
  UpgradeNote.AutoSize := False;
  UpgradeNote.WordWrap := True;
  UpgradeNote.Left := 0;
  UpgradeNote.Top := WizardForm.DirEdit.Top + WizardForm.DirEdit.Height + ScaleY(16);
  UpgradeNote.Width := WizardForm.SelectDirPage.Width;
  UpgradeNote.Height := ScaleY(48);
  WizardForm.DirEdit.OnChange := @DirChanged;
  { stay where Nightperch already is, unless a folder was given on the command line }
  if (ExpandConstant('{param:DIR|}') = '') and RegQueryStringValue(HKA, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{6F1D7C1E-5B7A-4C57-9C0E-C7A9A1E3C7F1}_is1', 'Inno Setup: App Path', Before) and IsInstalledIn(Before) then
    WizardForm.DirEdit.Text := Before;
  DirChanged(nil);
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpReady) and IsInstalledIn(WizardDirValue) then
    WizardForm.NextButton.Caption := 'Upgrade';
end;

{ Uninstalling removes the whole folder, so a folder with other things in it is still asked about. }
function NextButtonClick(CurPageID: Integer): Boolean;
var
  Found: TFindRec;
  Other: Boolean;
begin
  Result := True;
  if (CurPageID <> wpSelectDir) or IsInstalledIn(WizardDirValue) then exit;
  Other := False;
  if FindFirst(AddBackslash(WizardDirValue) + '*', Found) then begin
    try
      repeat
        if (Found.Name <> '.') and (Found.Name <> '..') then Other := True;
      until Other or not FindNext(Found);
    finally
      FindClose(Found);
    end;
  end;
  if Other then
    Result := SuppressibleMsgBox('This folder already has files in it, and uninstalling Nightperch would delete them too.' + #13#10#13#10 + 'Install here anyway?', mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDYES) = IDYES;
end;
