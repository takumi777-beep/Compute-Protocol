# T1 honest A
python3 p2p_fortress.py --port 9001 --layer 0 --peer 127.0.0.1:9002 --tokens 120
# T2 honest B
python3 p2p_fortress.py --port 9002 --layer 1 --peer 127.0.0.1:9001 --tokens 120
# T3 free-rider C: consumes, never serves
python3 p2p_fortress.py --port 9003 --layer 1 --peer 127.0.0.1:9001 --leech --tokens 60
# T4a DoS: flood >50 req/s -> RATE LIMIT drop
python3 p2p_fortress.py --port 9004 --layer 1 --peer 127.0.0.1:9001 --burst --tokens 5000
# T4b spoof + replay
python3 p2p_fortress.py --port 9005 --layer 1 --peer 127.0.0.1:9001 --attack spoof
python3 p2p_fortress.py --port 9005 --layer 1 --peer 127.0.0.1:9001 --attack replay