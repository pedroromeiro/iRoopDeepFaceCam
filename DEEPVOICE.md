# DeepVoice em tempo real

Integração de voz clonada (**Fish Audio**) com transcrição (**Gemini**) e chamadas pelo **MicroSIP**, usando o cabo virtual **VB-CABLE** no Windows.

## Requisitos

- Windows, Python (venv do projeto), VB-CABLE e MicroSIP
- Chaves em `fish_api_key.txt` e `gemini_api_key.txt` (não versionadas)
- Painel da URA: https://github.com/pedroromeiro/ura-lab21c

## Uso rápido

```bat
venv\Scripts\python.exe voice_fish.py --pick-voice
venv\Scripts\python.exe voice_fish.py --input 11 --output 23 --voice <REFERENCE_ID> --stt gemini
```

Use `--list-devices` para ver os índices do seu microfone e da saída CABLE Input. O `--pick-voice` lista as vozes da conta Fish com nome e ID e salva a escolha em `voice_id.txt`.

No MicroSIP:

- Microfone = **CABLE Output**
- Alto-falante = **fones**
- Echo cancellation = desligado (para preservar a voz clonada)

No painel da URA, a seção **Áudio do MicroSIP** lista e salva esses dispositivos no `MicroSIP.ini`; salvar reinicia o MicroSIP.

## Atalhos

- `start_face_voice.bat`: sobe o iRoop + o voice_fish, com seletor de voz.
- O atalho `deepvoice_call.bat` fica no repositório da URA e também abre o painel.

## Segurança

Não faça commit de chaves, `voice_live.log`, gravações (`*.wav`) ou modelos grandes. Use voz clonada apenas com consentimento e dentro da lei.
