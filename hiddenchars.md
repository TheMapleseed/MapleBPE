Malicious packet and payload injection often relies on invisible, hidden, or special Unicode and ASCII control characters to bypass Web Application Firewalls (WAFs), evade signature-based intrusion detection systems (IDS), confuse parsers (HTTP request smuggling), or spoof visual text.
Here is a comprehensive breakdown of these characters, categorized by how they operate in network traffic and application parsers.

1. ASCII Control Characters (C0 & C1)

Non-printable control characters are frequently used to manipulate protocol parsing, terminate strings early, or inject new headers.

Character Name	Hex / Escape	Usage in Injection & Evasion
Null Byte (NUL)	0x00 (%00)	Terminates strings prematurely in C/C++-based parsers, allowing attackers to bypass file extension checks or truncate logging.
Line Feed (LF)	0x0A (%0A, \n)	Core component of CRLF Injection and HTTP Response Splitting; tricks servers into interpreting payload data as new headers or a new request body.
Carriage Return (CR)	0x0D (%0D, \r)	Paired with LF to forge HTTP headers, SMTP commands, or log entries (Log Injection).
Horizontal Tab (HT)	0x09 (%09, \t)	Replaces standard spaces (0x20) in SQL injection (SELECT%09*) or command injection to bypass naive space-filtering WAF rules.
Vertical Tab (VT)	0x0B (%0B)	Acts as whitespace in certain SQL engines (like MySQL/MSSQL) and HTTP parsers while being ignored by basic regex filters.
Form Feed (FF)	0x0C (%0C)	Treated as valid whitespace in many web browsers and SQL parsers, used to break up signatures like <script>.
Backspace (BS)	0x08 (%08)	Used in terminal/log injection to overwrite previous characters when logs are viewed in a terminal emulator.
Escape (ESC)	0x1B (%1B)	Used in ANSI Escape Sequence Injection to manipulate terminal displays, hide malicious log lines, or execute terminal vulnerabilities.
Delete (DEL)	0x7F (%7F)	Often stripped by backend parsers after passing through a WAF, allowing split keywords (e.g., SEL[0x7F]ECT → SELECT).


2. Zero-Width & Invisible Unicode Characters

These characters occupy zero visual width. They are widely used to evade keyword blacklists, break regex matching, and hide malicious instructions (e.g., prompt injection or phishing URLs).
• Zero-Width Space (ZWSP) – U+200B (%E2%80%8B): Inserted inside blocked keywords (e.g., java<U+200B>script:). If the backend strips invisible Unicode before execution, the payload reassembles.
• Zero-Width Non-Joiner (ZWNJ) – U+200C (%E2%80%8C): Prevents characters from joining visually while breaking exact string matches in IDS/IPS signatures.
• Zero-Width Joiner (ZWJ) – U+200D (%E2%80%8D): Similar to ZWNJ; frequently used to bypass filters scanning for specific domain names or payloads.
• Word Joiner (WJ) – U+2060 (%E2%81%A0): An invisible character that prevents line breaks; used to obfuscate payloads in text-based protocols.
• Zero-Width No-Break Space / Byte Order Mark (BOM) – U+FEFF (%EF%BB%BF): Placed at the start of a packet or payload to confuse encoding detection or bypass signature matching at offset 0.
• Soft Hyphen (SHY) – U+00AD (%C2%AD): Invisible unless a line wraps; often stripped by normalization engines after WAF inspection.
• Mongolian Vowel Separator (MVS) – U+180E: Treated as whitespace by older Unicode standards and ignored by many modern filters.

3. Alternative Unicode Whitespace Characters

Many parsers treat non-standard Unicode spaces identically to a standard ASCII space (0x20), whereas security filters might only check for 0x20.
• Non-Breaking Space (NBSP) – U+00A0 (%C2%A0): Frequently used in XSS and SQLi payloads where 0x20 is blocked.
• En Space / Em Space – U+2002 / U+2003: Wide spaces used to evade strict regex patterns.
• Thin Space / Hair Space – U+2009 / U+200A: Visually nearly invisible; bypasses WAFs that don't normalize Unicode whitespace.
• Ideographic Space – U+3000: Full-width space commonly parsed as a delimiter in Asian-language systems and certain SQL dialects.
• Line Separator (LS) & Paragraph Separator (PS) – U+2028 / U+2029: Treated as valid line terminators in JavaScript engines (breaking out of JS string contexts in XSS) even when \n and \r are filtered.

4. Bidirectional (BiDi) Text Control Characters

BiDi characters dictate whether text renders Left-to-Right (LTR) or Right-to-Left (RTL). Attackers use them to visually disguise malicious payloads or reverse how code/filenames appear to human analysts.
• Right-to-Left Override (RLO) – U+202E (%E2%80%AE): Reverses the rendering order of subsequent characters (e.g., turning exe.txt visually into txt.exe, or hiding malicious logic in source code).
• Left-to-Right Override (LRO) – U+202D: Forces LTR rendering to counteract RTL contexts.
• Right-to-Left Isolate (RLI) / Left-to-Right Isolate (LRI) – U+2067 / U+2066: Isolates directional text chunks, used in Trojan Source attacks to make malicious code look benign during code review.
• Pop Directional Formatting (PDF) – U+202C: Ends the scope of an override character.

5. Unicode Tags & Variation Selectors

These characters modify preceding characters or carry hidden metadata without rendering any visible glyphs.
• Unicode Tag Block – U+E0000 to U+E007F: Completely invisible characters originally deprecated for language tagging. Attackers map ASCII characters to this block to smuggle hidden commands (widely used in LLM prompt injection and covert data exfiltration).
• Variation Selectors – U+FE00 to U+FE0F & U+E0100 to U+E01EF: Used to alter the visual glyph of emojis or CJK characters. Because they are invisible when attached to standard ASCII characters, they can encode hidden binary data inside seemingly normal text.

6. Homoglyphs & Normalization-Abusing Characters

While visually similar rather than strictly invisible, these characters exploit Unicode Normalization (NFC, NFD, NFKC, NFKD) to bypass filters:
• Fullwidth ASCII Variants (U+FF01 to U+FF5E): Characters like ＜ (U+FF1C) or ＇ (U+FF07) pass through a WAF undetected because they aren't < or '. When the backend application applies NFKC/NFKD normalization, they convert directly into active syntax characters (< and ').
• Overlong UTF-8 Encodings: Representing a standard ASCII character (like / or .) using multiple bytes (e.g., %C0%AF for /) to bypass directory traversal filters (../) on older or misconfigured parsers.

Defensive Mitigation Strategies

• Normalize Early: Always apply strict Unicode normalization (such as NFKC) and URL decoding before running security checks, WAF rules, or input validation.
• Strict Allowlisting: Enforce strict character allowlists (e.g., [a-zA-Z0-9_-]) rather than trying to blocklist known bad characters.
• Strip Control & Invisible Characters: Explicitly strip C0/C1 control characters, zero-width spaces, BiDi overrides, and Unicode tag blocks (U+E0000–U+E007F) at the ingress proxy/WAF layer unless strictly required by business logic.
Would you like to narrow this down by exploring:
Specific detection regex or WAF rules to catch these charactersProtocol-specific behaviors (e.g., HTTP/2 smuggling vs. SQL parser handling)Packet capture examples showing how these look in raw hex/Wireshark
