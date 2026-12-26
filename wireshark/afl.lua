-- Lab 7: a Wireshark dissector for my AFL protocol.
-- Install: copy this file into Wireshark's personal Lua plugins folder
-- (Help > About Wireshark > Folders > "Personal Lua Plugins"), then restart Wireshark
-- or press Ctrl+Shift+L. It decodes UDP port 50007.

local afl = Proto("afl", "AFL Adaptive-FEC Link Protocol")

local fec_names = { [0] = "No FEC", [1] = "RS(255,239) OTN GFEC", [2] = "RS(255,223)", [3] = "RS(255,191)" }
local fec_nsym  = { [0] = 0, [1] = 16, [2] = 32, [3] = 64 }
local types     = { [1] = "DATA", [2] = "ACK" }

local f_fas   = ProtoField.bytes("afl.fas", "Frame alignment (FAS)")
local f_mode  = ProtoField.uint8("afl.fec_mode", "FEC mode (majority of 3)", base.DEC, fec_names)
local f_type  = ProtoField.uint8("afl.type", "Type", base.DEC, types)
local f_src   = ProtoField.uint8("afl.src", "Source", base.DEC)
local f_dst   = ProtoField.uint8("afl.dst", "Destination", base.DEC)
local f_seq   = ProtoField.uint16("afl.seq", "Sequence number", base.DEC)
local f_len   = ProtoField.uint16("afl.len", "Payload length", base.DEC)
local f_data  = ProtoField.bytes("afl.payload", "Payload (first block)")
local f_crc   = ProtoField.uint32("afl.crc", "CRC-32", base.HEX)
local f_par   = ProtoField.bytes("afl.parity", "RS parity bytes")
afl.fields = { f_fas, f_mode, f_type, f_src, f_dst, f_seq, f_len, f_data, f_crc, f_par }

function afl.dissector(buf, pinfo, tree)
  if buf:len() < 5 + 11 then return 0 end
  pinfo.cols.protocol = "AFL"
  local t = tree:add(afl, buf(), "AFL Adaptive-FEC Link Protocol")
  t:add(f_fas, buf(0, 2))
  if buf(0, 2):uint() ~= 0xF628 then
    t:add_expert_info(PI_MALFORMED, PI_ERROR, "alignment word damaged (expected F6 28)")
  end
  local a, b, c = buf(2, 1):uint(), buf(3, 1):uint(), buf(4, 1):uint()
  local mode = bit.bor(bit.band(a, b), bit.band(a, c), bit.band(b, c))
  t:add(f_mode, buf(2, 3), mode)
  local nsym = fec_nsym[mode] or 0
  local k = 255 - nsym
  -- Reed-Solomon here is 'systematic': the first block starts with the inner frame in clear,
  -- so the header can be read without running the decoder (it may still contain bit errors!).
  local hdr = buf(5)
  local ftype, seq, plen = hdr(0, 1):uint(), hdr(3, 2):uint(), hdr(5, 2):uint()
  t:add(f_type, hdr(0, 1)); t:add(f_src, hdr(1, 1)); t:add(f_dst, hdr(2, 1))
  t:add(f_seq, hdr(3, 2)); t:add(f_len, hdr(5, 2))
  local inner = 7 + plen + 4
  if nsym == 0 then
    if plen > 0 then t:add(f_data, hdr(7, plen)) end
    if hdr:len() >= inner then t:add(f_crc, hdr(7 + plen, 4)) end
  else
    local first = math.min(k, inner)
    if first > 7 then t:add(f_data, hdr(7, math.min(plen, first - 7))) end
    if hdr:len() >= first + nsym then t:add(f_par, hdr(first, nsym)) end
  end
  pinfo.cols.info = string.format("%s SEQ=%d LEN=%d  [%s]", types[ftype] or "?", seq, plen,
                                  fec_names[mode] or "?")
  return buf:len()
end

DissectorTable.get("udp.port"):add(50007, afl)
