# Busca do 114 no Kaggle

`busca_114_gpu.py` percorre valores de `|p|=|x+y|` em uma faixa de dígitos e
`|z|` em outra. Os limites de dígitos são inclusivos. Com os padrões atuais:

- `p`, de 15 a 18 dígitos: `10^14 <= |p| < 10^18`;
- `z`, de 19 a 20 dígitos: `10^18 <= |z| < 10^20`;
- são considerados os sinais positivo e negativo de `p` e de `z`.

O programa exige CUDA no Kaggle e pode exigir duas GPUs. A fatoração e a
obtenção das raízes modulares ainda acontecem no CPU; as GPUs filtram os
levantamentos de `z`. Portanto, o limite diário interrompe entre lotes, mas
um lote em andamento termina antes de salvar o próximo checkpoint.

## Primeira execução

Disponibilize `busca_114_gpu.py` no notebook e execute:

```bash
python /kaggle/working/busca_114_gpu.py \
  --p-digits-min 15 --p-digits-max 18 \
  --z-digits-min 19 --z-digits-max 20 \
  --hours 8 --p-batch-size 100 \
  --require-two-gpus
```

O checkpoint e as soluções são gravados atomicamente/por append em
`/kaggle/working/checkpoint_114_gpu.json` e
`/kaggle/working/solucoes_114_gpu.txt`. O checkpoint só avança depois que o
lote inteiro tiver sido processado. Se o processo for interrompido durante um
lote, esse lote será refeito na retomada, sem pular valores.

## Retomar em outra execução

Use os mesmos limites de dígitos, restaure o checkpoint anterior para
`/kaggle/working` e execute com `--resume`. Por exemplo, se o checkpoint foi
anexado como dataset de entrada:

```bash
cp /kaggle/input/SEU_DATASET/checkpoint_114_gpu.json /kaggle/working/
if [ -f /kaggle/input/SEU_DATASET/solucoes_114_gpu.txt ]; then
  cp /kaggle/input/SEU_DATASET/solucoes_114_gpu.txt /kaggle/working/
fi
python /kaggle/working/busca_114_gpu.py \
  --p-digits-min 15 --p-digits-max 18 \
  --z-digits-min 19 --z-digits-max 20 \
  --hours 8 --p-batch-size 100 \
  --require-two-gpus --resume
```

Ao final de cada sessão, salve/baixe os dois arquivos de `/kaggle/working` e
anexe-os à execução seguinte. O sistema valida que alvo e faixas do checkpoint
coincidem com os argumentos; mudar a faixa exige iniciar outro checkpoint.
`--hours` pode variar entre dias.
Se já houver checkpoint e a intenção for começar de novo, use `--restart`;
sem `--resume` nem `--restart`, o programa recusa sobrescrever o progresso.

Para validar a lógica sem CUDA, rode `python busca_114_gpu.py --self-test` ou
`python -m unittest -v test_busca_114_gpu.py`. O modo de busca, por outro lado,
precisa de uma GPU CUDA visível no Kaggle.
