# Export the TLS-inspection CA chain seen for a host (everything above the leaf) to certs/corporate-ca.pem.
# Only needed behind a TLS-inspecting proxy; the file is git-ignored and passed to `docker build` as a secret.
param([string]$HostName = "download.pytorch.org", [string]$OutFile = "certs/corporate-ca.pem")

$tcp = New-Object Net.Sockets.TcpClient($HostName, 443)
$ssl = New-Object Net.Security.SslStream($tcp.GetStream(), $false, { $true })
$ssl.AuthenticateAsClient($HostName)
$leaf = New-Object Security.Cryptography.X509Certificates.X509Certificate2($ssl.RemoteCertificate)
$chain = New-Object Security.Cryptography.X509Certificates.X509Chain
[void]$chain.Build($leaf)
$tcp.Close()

New-Item -ItemType Directory -Force -Path (Split-Path $OutFile) | Out-Null
$pem = foreach ($el in ($chain.ChainElements | Select-Object -Skip 1)) {
    $c = $el.Certificate
    "# " + $c.Subject
    "-----BEGIN CERTIFICATE-----"
    [Convert]::ToBase64String($c.RawData, "InsertLineBreaks")
    "-----END CERTIFICATE-----"
}
$pem -join "`n" | Out-File -FilePath $OutFile -Encoding ascii
Write-Output "wrote $OutFile with $(($chain.ChainElements.Count) - 1) CA certificate(s): $(($chain.ChainElements | Select-Object -Skip 1 | ForEach-Object { $_.Certificate.Subject }) -join ' ; ')"
