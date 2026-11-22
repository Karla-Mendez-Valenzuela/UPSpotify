param([string]$Salida = (Join-Path $PSScriptRoot 'voz.wav'))

Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speaker.Rate = -2
    $speaker.SetOutputToWaveFile($Salida)
    $speaker.Speak('Search for Metallica, The Unforgiven.')
} finally {
    $speaker.Dispose()
}
