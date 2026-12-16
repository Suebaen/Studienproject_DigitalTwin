#!/bin/bash
# Sumo driver on the real JetBot, run ON the bot (needs ./start_all.sh 42 running in another terminal).
# Install once from the PC:
#   scp -r <opencv pylibs> jetbot@<bot>:~/jetbot_ros/pylibs
#   scp src/sumo_driver_node.py src/sumo_train.py src/sumo_bot.sh models/sumo_net.onnx jetbot@<bot>:~/jetbot_ros/sumo/
# Use:
#   ~/jetbot_ros/sumo/sumo_bot.sh          drives (slow) after 'go' + Enter, 'stop' pauses, Ctrl+C quits
#   ~/jetbot_ros/sumo/sumo_bot.sh dry      only prints what it would do
#   ~/jetbot_ros/sumo/sumo_bot.sh fast     full fight speed (after 'go')
#   extra ROS parameters go at the end, e.g.  sumo_bot.sh -p push_dist:=0.25
mode=slow
case "$1" in dry|slow|fast) mode=$1; shift ;; esac
case $mode in
    dry)  args="-p dry:=true" ;;
    slow) args="-p dry:=false -p max_speed:=0.2 -p cruise_speed:=0.15 -p search_w:=2.0" ;;
    fast) args="-p dry:=false" ;;
esac
docker ps --format '{{.Names}}' | grep -qx jetbot_bringup || { echo "jetbot_bringup is not running - start ./start_all.sh 42 first"; exit 1; }
# a driver left over from a dropped SSH session would keep driving: stop it before and after
stop_driver() { docker exec jetbot_bringup pkill -INT -f sumo_driver_node.py 2>/dev/null; }
stop_driver; sleep 1
trap 'stop_driver; exit' HUP INT TERM
trap 'stop_driver' EXIT
tty=; [ -t 0 ] && tty=-t
# in the background + wait: the traps then fire at once instead of after docker exec returns
docker exec -i $tty jetbot_bringup bash -c "source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=42 PYTHONPATH=/jetbot/pylibs:\$PYTHONPATH; exec python3 -u /jetbot/sumo/sumo_driver_node.py --ros-args $args $*" <&0 &
wait $!
