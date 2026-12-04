#!/bin/bash
awk '{v=$NF} v!="0" && v!="0/0/0" && v!="0/0" && v !~ /^[0-9]+\/[0-9]+$/ {print}' "$1/report.txt" | wc -l
