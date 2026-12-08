param(
    [ValidateSet('192.168.77.10', '192.168.127.10')]
    [string]$Address = '192.168.77.10',
    [switch]$HeadCamera,
    [switch]$Usb
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$target = "sunrise@$Address"
$boardRepo = 'workspaces/g1-kt-dogwalk'
$revision = git -C $repo rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw 'Cannot find the local project commit.' }
$branch = "pc/gui-$revision"
$checkout = "workspaces/g1-kt-viewer-$revision"
git -C $repo push "${target}:$boardRepo" "HEAD:refs/heads/$branch"
if ($LASTEXITCODE -ne 0) { throw 'Git transfer failed. Check the S100 Ethernet link and SSH login.' }
$steps = @(
    "cd ~/$boardRepo",
    "if [ ! -d ~/$checkout ]; then git worktree add --detach ~/$checkout $branch; fi",
    "cd ~/$checkout",
    "git rev-parse HEAD | grep -qx $revision",
    'source ~/g1/ros-env.sh'
)
$options = ' --head-sdk'
if ($HeadCamera) {
    $g1 = 'unitree@192.168.123.164'
    $build = "g++ -O2 -std=c++14 ~/g1-kt-rgbd.cpp -lrealsense2 -o ~/g1-rgbd-stream.new && mv ~/g1-rgbd-stream.new ~/g1-rgbd-stream"
    $steps += "scp -o ConnectTimeout=5 gui/g1_rgbd.cpp ${g1}:~/g1-kt-rgbd.cpp"
    $steps += "ssh -o ConnectTimeout=5 $g1 '$build'"
    $options = " --head-ssh $g1"
}
if ($Usb) { $options += ' --usb /dev/video0' }
$steps += "exec /usr/bin/python3 -u gui/server.py --bind $Address --output ~/workspaces/g1-kt-dogwalk/data/kt$options"
Write-Host "S100 viewer: http://${Address}:8765  (Ctrl+C to stop)"
ssh -t $target ($steps -join ' && ')
exit $LASTEXITCODE
