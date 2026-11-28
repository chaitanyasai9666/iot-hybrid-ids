# Live attack lab

Run these attacks **only against your own lab VMs** on an isolated network (VirtualBox/VMware "Host-only" or "Internal" network).

## Machines

| VM | Role | Example IP |
|---|---|---|
| Kali Linux | Attacker | 192.168.56.10 |
| Ubuntu (IDS + victim) | Runs Suricata, `live_ids.py`, dashboard, and SSH/HTTP/FTP services as the target | 192.168.56.20 |

## 1. Set up the IDS VM (Ubuntu)

```bash
sudo apt update && sudo apt install -y suricata python3-venv git openssh-server vsftpd
git clone https://github.com/chaitanyasai9666/iot-hybrid-ids.git && cd iot-hybrid-ids
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Add our rules to Suricata. In `/etc/suricata/suricata.yaml`:
- set `HOME_NET: "[192.168.56.0/24]"`
- under `rule-files:` add the full path to `rules/iot.rules`
- set `af-packet: - interface:` to your lab interface (check with `ip a`, e.g. `enp0s8`)

```bash
sudo suricata -T -c /etc/suricata/suricata.yaml      # check the config and rules
sudo systemctl restart suricata
```

## 2. Train the live model

Copy the CICIoT2023 CSVs into `data/CICIoT2023/`, then:

```bash
.venv/bin/python train.py --data data/CICIoT2023 --features live --max-rows-per-file 20000
```

## 3. Start the sensor and dashboard

```bash
export TELEGRAM_BOT_TOKEN=...   # from @BotFather (optional)
export TELEGRAM_CHAT_ID=...     # your chat id (optional)
sudo -E .venv/bin/python live_ids.py --iface enp0s8 --eve /var/log/suricata/eve.json --ignore 192.168.56.1
.venv/bin/python dashboard.py --host 0.0.0.0     # open http://192.168.56.20:8000
```

## 4. Attack from Kali

Run one at a time and write down what each layer caught.

| Attack | Command | Expected class |
|---|---|---|
| Port scan | `nmap -sS -p 1-1000 192.168.56.20` | Recon |
| OS scan | `sudo nmap -O 192.168.56.20` | Recon |
| SYN flood | `sudo hping3 -S --flood -p 80 192.168.56.20` (stop after ~10 s) | DoS |
| UDP flood | `sudo hping3 --udp --flood -p 53 192.168.56.20` | DoS |
| ICMP flood | `sudo hping3 --icmp --flood 192.168.56.20` | DoS |
| SSH brute force | `hydra -l root -P /usr/share/wordlists/rockyou.txt ssh://192.168.56.20 -t 4` | BruteForce |
| FTP brute force | `hydra -l admin -P /usr/share/wordlists/rockyou.txt ftp://192.168.56.20` | BruteForce |
| Normal traffic | browse, `ping -c 5`, `curl` the victim | No alert |

Record for each attack: detected (yes/no), which layer (rules / ml / anomaly), time to first alert, and false alarms during normal traffic. That table is your live-testing result.

## 5. Check the live features first

Before trusting ML results, compare live feature values with dataset rows of the same attack:

```bash
.venv/bin/python -c "import pandas as pd; from ids.features_live import LIVE_FEATURES as F; df=pd.read_csv('data/CICIoT2023/part-00000.csv'); print(df[df.label=='DoS-SYN_Flood'][F].describe().T)"
```

If the ranges differ a lot from what the sensor computes, fix `ids/features_live.py` before collecting results.
